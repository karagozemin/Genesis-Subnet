"""
TAU Subnet — Validator
========================

The validator orchestrates the entire epoch cycle:

    1. Generate tasks              (TaskGenerator)
    2. Apply distribution shift    (DistributionShiftEngine)
    3. Dispatch tasks to miners
    4. Collect responses
    5. Score each miner            (scoring.py)
    6. Compute diversity factors   (diversity.py)
    7. Run slashing checks         (slashing.py)
    8. Distribute rewards          (economics.py)
    9. Persist epoch state         (SQLite)

This module ties every component together into a single,
deterministic validation pipeline.
"""

from __future__ import annotations

import copy
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from tau.config import SubnetConfig, DEFAULT_CONFIG
from tau.task_generator import TaskGenerator, Task
from tau.distribution_shift import DistributionShiftEngine, ShiftReport
from tau.miner import BaseMiner, MinerResponse
from tau.scoring import ScoreBreakdown, score_miner_epoch
from tau.diversity import compute_diversity_factors, detect_collusion_pairs
from tau.slashing import SlashingEngine, SlashEvent
from tau.economics import EconomicsEngine, EpochRewardReport


class Validator:
    """Full validation pipeline for the TAU subnet.

    Parameters
    ----------
    miners : list[BaseMiner]
        Registered miners participating in the subnet.
    config : SubnetConfig
        Global subnet configuration.
    db_path : str | Path | None
        Path to SQLite database for state persistence.
        If ``None``, state is kept in-memory only.
    """

    def __init__(
        self,
        miners: List[BaseMiner],
        config: SubnetConfig = DEFAULT_CONFIG,
        db_path: Optional[str | Path] = None,
    ) -> None:
        self.config = config
        self.miners = {m.uid: m for m in miners}

        # Sub-engines
        self.task_gen = TaskGenerator(config)
        self.shift_engine = DistributionShiftEngine(config)
        self.slash_engine = SlashingEngine(config.slashing)
        self.econ_engine = EconomicsEngine(config.economics)

        # State
        self.epoch_results: List[EpochResult] = []

        # Persistence
        self._db_path = str(db_path) if db_path else ":memory:"
        self._init_db()

    # ── Main loop ───────────────────────────────────────────────────

    def run_epoch(self, epoch: int) -> "EpochResult":
        """Execute a complete validation epoch.

        This is the heart of the subnet — deterministic given
        ``(config.seed, epoch)``.
        """
        # 1. Generate tasks
        tasks = self.task_gen.generate_epoch_tasks(epoch)

        # 2. Deep-copy tasks for shift (originals kept for base scoring)
        shifted_tasks = copy.deepcopy(tasks)
        shift_report = self.shift_engine.apply_shift(shifted_tasks, epoch)

        # 3 & 4. Dispatch and collect
        all_responses: Dict[int, List[MinerResponse]] = {}
        for uid, miner in self.miners.items():
            responses = [miner.forward(task, epoch) for task in tasks]
            all_responses[uid] = responses

        # 5. Score
        score_breakdowns: Dict[int, ScoreBreakdown] = {}
        for uid, responses in all_responses.items():
            breakdown = score_miner_epoch(
                miner_uid=uid,
                responses=responses,
                tasks=tasks,
                shifted_tasks=shifted_tasks,
                weights=self.config.scoring,
            )
            score_breakdowns[uid] = breakdown

        composite_scores = {uid: sb.composite for uid, sb in score_breakdowns.items()}

        # 6. Diversity
        diversity_factors = compute_diversity_factors(all_responses, self.config.diversity)

        # 7. Slashing
        self.slash_engine.record_scores(epoch, composite_scores)
        collusion_pairs = detect_collusion_pairs(
            all_responses,
            threshold=self.config.slashing.collusion_similarity,
        )
        slash_events = self.slash_engine.evaluate(epoch, composite_scores, collusion_pairs)
        slash_penalties = self.slash_engine.get_slash_penalties(epoch)

        # 8. Rewards
        stakes = {uid: m.stake for uid, m in self.miners.items()}
        reward_report = self.econ_engine.distribute_rewards(
            epoch=epoch,
            composite_scores=composite_scores,
            stakes=stakes,
            diversity_factors=diversity_factors,
            slash_penalties=slash_penalties,
        )

        # Bundle result
        result = EpochResult(
            epoch=epoch,
            shift_report=shift_report,
            score_breakdowns=score_breakdowns,
            diversity_factors=diversity_factors,
            slash_events=slash_events,
            reward_report=reward_report,
        )
        self.epoch_results.append(result)

        # 9. Persist
        self._persist_epoch(result)

        return result

    def run_all_epochs(self) -> List["EpochResult"]:
        """Run the full simulation across all configured epochs."""
        results = []
        for epoch in range(self.config.num_epochs):
            result = self.run_epoch(epoch)
            results.append(result)
        return results

    # ── Persistence ─────────────────────────────────────────────────

    def _init_db(self) -> None:
        conn = sqlite3.connect(self._db_path)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS epoch_state (
                epoch       INTEGER PRIMARY KEY,
                scores_json TEXT NOT NULL,
                rewards_json TEXT NOT NULL,
                slashes_json TEXT NOT NULL,
                shift_json  TEXT NOT NULL
            )
        """)
        conn.commit()
        conn.close()

    def _persist_epoch(self, result: "EpochResult") -> None:
        conn = sqlite3.connect(self._db_path)
        scores = {
            uid: {
                "accuracy": sb.accuracy,
                "robustness": sb.robustness,
                "consistency": sb.consistency,
                "overconfidence_penalty": sb.overconfidence_penalty,
                "composite": sb.composite,
            }
            for uid, sb in result.score_breakdowns.items()
        }
        rewards = result.reward_report.miner_rewards
        slashes = [
            {
                "miner_uid": ev.miner_uid,
                "reason": ev.reason,
                "penalty": ev.penalty_fraction,
                "details": ev.details,
            }
            for ev in result.slash_events
        ]
        shift = {
            "noise_magnitude": result.shift_report.noise_magnitude,
            "context_scale": result.shift_report.context_scale_factor,
            "template_rotation": result.shift_report.template_rotation,
            "tasks_mutated": result.shift_report.num_tasks_mutated,
        }
        conn.execute(
            "INSERT OR REPLACE INTO epoch_state VALUES (?, ?, ?, ?, ?)",
            (
                result.epoch,
                json.dumps(scores),
                json.dumps(rewards),
                json.dumps(slashes),
                json.dumps(shift),
            ),
        )
        conn.commit()
        conn.close()


class EpochResult:
    """Immutable record of a completed epoch."""

    def __init__(
        self,
        epoch: int,
        shift_report: ShiftReport,
        score_breakdowns: Dict[int, ScoreBreakdown],
        diversity_factors: Dict[int, float],
        slash_events: List[SlashEvent],
        reward_report: EpochRewardReport,
    ) -> None:
        self.epoch = epoch
        self.shift_report = shift_report
        self.score_breakdowns = score_breakdowns
        self.diversity_factors = diversity_factors
        self.slash_events = slash_events
        self.reward_report = reward_report

    def summary(self) -> str:
        """Human-readable epoch summary."""
        lines = [
            f"\n{'='*60}",
            f"  EPOCH {self.epoch} RESULTS",
            f"{'='*60}",
            f"  Distribution Shift: noise={self.shift_report.noise_magnitude:.4f}, "
            f"ctx_scale={self.shift_report.context_scale_factor:.3f}, "
            f"mutated={self.shift_report.num_tasks_mutated} tasks",
            f"{'─'*60}",
            f"  {'Miner':>6} │ {'Acc':>6} │ {'Rob':>6} │ {'Con':>6} │ {'OC Pen':>6} │ {'Score':>6} │ {'Div':>5} │ {'Reward':>8}",
            f"  {'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*6}─┼─{'─'*5}─┼─{'─'*8}",
        ]
        for uid in sorted(self.score_breakdowns.keys()):
            sb = self.score_breakdowns[uid]
            div = self.diversity_factors.get(uid, 1.0)
            reward = self.reward_report.miner_rewards.get(uid, 0.0)
            lines.append(
                f"  {uid:>6} │ {sb.accuracy:>6.3f} │ {sb.robustness:>6.3f} │ "
                f"{sb.consistency:>6.3f} │ {sb.overconfidence_penalty:>6.3f} │ "
                f"{sb.composite:>6.3f} │ {div:>5.3f} │ {reward:>8.5f}"
            )

        if self.slash_events:
            lines.append(f"\n  ⚠ SLASHING EVENTS:")
            for ev in self.slash_events:
                lines.append(f"    • Miner {ev.miner_uid}: {ev.reason} — {ev.details}")

        return "\n".join(lines)
