"""
TAU Subnet — Slashing Engine
==============================

Implements economic slashing conditions.  A miner is slashed when any
of the following triggers fire:

1. **Collapse** — Score drops by more than ``collapse_threshold``
   between consecutive epochs.
2. **Collusion** — Cosine similarity with another miner's output
   exceeds ``collusion_similarity``.
3. **Exploit pattern** — The miner achieves suspiciously identical
   high scores for ``exploit_repeat_limit`` consecutive epochs
   (deterministic gaming detected).

When slashed, ``slash_fraction`` of the miner's pending reward is
burned.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from tau.config import SlashingConfig, DEFAULT_CONFIG


@dataclass
class SlashEvent:
    """Record of a slashing event."""
    miner_uid: int
    epoch: int
    reason: str
    penalty_fraction: float
    details: str = ""


class SlashingEngine:
    """Stateful slashing tracker across epochs.

    Keeps a rolling window of scores per miner to detect collapse
    and exploit patterns.
    """

    def __init__(self, config: SlashingConfig = DEFAULT_CONFIG.slashing) -> None:
        self.cfg = config
        # miner_uid → list of composite scores (one per epoch)
        self._score_history: Dict[int, List[float]] = {}
        self._events: List[SlashEvent] = []

    @property
    def events(self) -> List[SlashEvent]:
        return list(self._events)

    def record_scores(self, epoch: int, scores: Dict[int, float]) -> None:
        """Append epoch scores to the internal history."""
        for uid, score in scores.items():
            self._score_history.setdefault(uid, []).append(score)

    def evaluate(
        self,
        epoch: int,
        scores: Dict[int, float],
        collusion_pairs: List[Tuple[int, int, float]],
    ) -> List[SlashEvent]:
        """Run all slashing checks for the current epoch.

        Returns a list of :class:`SlashEvent` objects (may be empty).
        """
        events: List[SlashEvent] = []

        # 1. Collapse detection
        for uid, score in scores.items():
            history = self._score_history.get(uid, [])
            if len(history) >= 2:
                prev = history[-2]
                drop = prev - score
                if drop >= self.cfg.collapse_threshold:
                    ev = SlashEvent(
                        miner_uid=uid,
                        epoch=epoch,
                        reason="collapse",
                        penalty_fraction=self.cfg.slash_fraction,
                        details=f"Score dropped {prev:.3f} → {score:.3f} (Δ={drop:.3f})",
                    )
                    events.append(ev)

        # 2. Collusion detection
        flagged_uids: Set[int] = set()
        for uid_a, uid_b, sim in collusion_pairs:
            if sim >= self.cfg.collusion_similarity:
                for uid in (uid_a, uid_b):
                    if uid not in flagged_uids:
                        flagged_uids.add(uid)
                        ev = SlashEvent(
                            miner_uid=uid,
                            epoch=epoch,
                            reason="collusion",
                            penalty_fraction=self.cfg.slash_fraction,
                            details=f"Similarity with miner {uid_a if uid != uid_a else uid_b}: {sim:.4f}",
                        )
                        events.append(ev)

        # 3. Exploit pattern detection
        for uid, history in self._score_history.items():
            if len(history) >= self.cfg.exploit_repeat_limit:
                window = history[-self.cfg.exploit_repeat_limit:]
                if all(s > 0.85 for s in window):
                    variance = np.var(window)
                    if variance < 1e-4:  # suspiciously identical
                        ev = SlashEvent(
                            miner_uid=uid,
                            epoch=epoch,
                            reason="exploit_pattern",
                            penalty_fraction=self.cfg.slash_fraction,
                            details=f"Last {self.cfg.exploit_repeat_limit} scores: {[f'{s:.4f}' for s in window]}",
                        )
                        events.append(ev)

        self._events.extend(events)
        return events

    def get_slash_penalties(
        self,
        epoch: int,
    ) -> Dict[int, float]:
        """Return cumulative slash penalty fraction per miner for a given epoch."""
        penalties: Dict[int, float] = {}
        for ev in self._events:
            if ev.epoch == epoch:
                current = penalties.get(ev.miner_uid, 0.0)
                penalties[ev.miner_uid] = min(1.0, current + ev.penalty_fraction)
        return penalties
