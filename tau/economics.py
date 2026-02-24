"""
TAU Subnet — Economic Reward Distribution
===========================================

Implements the reward formula:

    Reward_i = Stake_i × NormalizedScore_i × DiversityFactor_i × (1 − SlashPenalty_i)

Where NormalizedScore is the miner's composite score divided by the
sum of all composite scores (proportional allocation from the fixed
epoch reward pool).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from tau.config import EconomicsConfig, DEFAULT_CONFIG


@dataclass
class EpochRewardReport:
    """Full reward breakdown for one epoch."""
    epoch: int
    total_pool: float
    miner_rewards: Dict[int, float]
    normalized_scores: Dict[int, float]
    diversity_factors: Dict[int, float]
    slash_penalties: Dict[int, float]


class EconomicsEngine:
    """Computes stake-weighted, diversity-adjusted rewards per epoch.

    Parameters
    ----------
    config : EconomicsConfig
        Economic parameters.
    """

    def __init__(self, config: EconomicsConfig = DEFAULT_CONFIG.economics) -> None:
        self.cfg = config
        self._reward_history: Dict[int, List[float]] = {}  # uid → [reward_per_epoch]

    def distribute_rewards(
        self,
        epoch: int,
        composite_scores: Dict[int, float],
        stakes: Dict[int, float],
        diversity_factors: Dict[int, float],
        slash_penalties: Dict[int, float],
    ) -> EpochRewardReport:
        """Allocate the epoch reward pool across miners.

        Parameters
        ----------
        composite_scores : dict[int, float]
            Miner UID → composite score from scoring engine.
        stakes : dict[int, float]
            Miner UID → current stake.
        diversity_factors : dict[int, float]
            Miner UID → diversity factor ∈ (0, 1].
        slash_penalties : dict[int, float]
            Miner UID → slash penalty fraction ∈ [0, 1].
        """
        # Normalise scores
        total_score = sum(composite_scores.values()) + 1e-12
        norm_scores = {
            uid: s / total_score for uid, s in composite_scores.items()
        }

        # Compute raw reward
        rewards: Dict[int, float] = {}
        for uid in composite_scores:
            stake = stakes.get(uid, 0.0)
            norm = norm_scores[uid]
            div = diversity_factors.get(uid, 1.0)
            slash = slash_penalties.get(uid, 0.0)

            raw = self.cfg.base_reward_pool * stake * norm * div
            reward = raw * (1.0 - slash)
            rewards[uid] = max(0.0, reward)

        # EMA smoothing
        for uid, reward in rewards.items():
            hist = self._reward_history.setdefault(uid, [])
            if hist:
                smoothed = (
                    self.cfg.reward_smoothing * reward
                    + (1.0 - self.cfg.reward_smoothing) * hist[-1]
                )
            else:
                smoothed = reward
            hist.append(smoothed)
            rewards[uid] = smoothed

        return EpochRewardReport(
            epoch=epoch,
            total_pool=self.cfg.base_reward_pool,
            miner_rewards=rewards,
            normalized_scores=norm_scores,
            diversity_factors=diversity_factors,
            slash_penalties=slash_penalties,
        )

    def cumulative_rewards(self) -> Dict[int, float]:
        """Return total rewards earned by each miner across all epochs."""
        return {
            uid: sum(hist) for uid, hist in self._reward_history.items()
        }
