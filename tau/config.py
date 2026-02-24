"""
TAU Subnet — Global Configuration
===================================

All hyperparameters, scoring weights, slashing thresholds, and
economic constants are centralised here for deterministic
reproducibility across validators.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class ScoringWeights:
    """Weights for the composite scoring formula.

    Score_i = α·Accuracy + β·Robustness + γ·Consistency − δ·OverconfidencePenalty
    """
    alpha: float = 0.40   # Accuracy weight
    beta: float = 0.25    # Robustness weight
    gamma: float = 0.20   # Consistency weight
    delta: float = 0.15   # Overconfidence penalty weight


@dataclass(frozen=True)
class SlashingConfig:
    """Thresholds that trigger economic slashing."""
    collapse_threshold: float = 0.35       # Score drop between consecutive epochs
    collusion_similarity: float = 0.92     # Cosine similarity ceiling between miner outputs
    exploit_repeat_limit: int = 3          # Max identical high-score patterns before flag
    slash_fraction: float = 0.50           # Fraction of pending reward slashed


@dataclass(frozen=True)
class DiversityConfig:
    """Parameters for output diversity enforcement."""
    similarity_threshold: float = 0.85     # Above this → diversity penalty kicks in
    penalty_scale: float = 0.30            # Maximum penalty magnitude


@dataclass(frozen=True)
class EconomicsConfig:
    """Reward distribution parameters."""
    base_reward_pool: float = 1.0          # TAO emitted per epoch (normalised)
    min_stake: float = 0.0                 # Minimum stake to participate
    reward_smoothing: float = 0.1          # EMA smoothing for reward history


@dataclass(frozen=True)
class TaskConfig:
    """Task generation parameters."""
    tasks_per_epoch: int = 20              # Number of tasks generated each epoch
    base_difficulty: float = 0.5           # Starting difficulty [0, 1]
    difficulty_increment: float = 0.03     # Per-epoch difficulty increase
    max_difficulty: float = 0.95           # Difficulty ceiling
    context_lengths: List[int] = field(default_factory=lambda: [64, 128, 256, 512])
    num_categories: int = 6                # Task category count


@dataclass(frozen=True)
class SubnetConfig:
    """Top-level subnet configuration aggregating all sub-configs."""
    scoring: ScoringWeights = ScoringWeights()
    slashing: SlashingConfig = SlashingConfig()
    diversity: DiversityConfig = DiversityConfig()
    economics: EconomicsConfig = EconomicsConfig()
    task: TaskConfig = TaskConfig()
    num_epochs: int = 10
    num_miners: int = 5
    seed: int = 42


# ── Singleton default config ────────────────────────────────────────
DEFAULT_CONFIG = SubnetConfig()
