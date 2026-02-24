"""
TAU Subnet — Distribution Shift Engine
========================================

Controls how the evaluation distribution changes across epochs.
The engine applies three classes of perturbation:

1. **Prompt mutation** — template rotation, synonym injection
2. **Noise injection** — Gaussian noise added to ground-truth vectors
3. **Context scaling** — change in expected context length

All perturbations are deterministic given ``(seed, epoch)``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List

import numpy as np

from tau.config import SubnetConfig, DEFAULT_CONFIG
from tau.task_generator import Task


@dataclass
class ShiftReport:
    """Summary of perturbations applied in a single epoch."""
    epoch: int
    noise_magnitude: float
    context_scale_factor: float
    template_rotation: int
    num_tasks_mutated: int


class DistributionShiftEngine:
    """Applies controlled, adversarial distribution shifts to task batches.

    The shift magnitude grows with epoch to stress-test miner robustness.

    Parameters
    ----------
    config : SubnetConfig
        Global subnet configuration.
    """

    def __init__(self, config: SubnetConfig = DEFAULT_CONFIG) -> None:
        self.base_seed = config.seed
        self.cfg = config.task

    # ── public API ──────────────────────────────────────────────────

    def apply_shift(self, tasks: List[Task], epoch: int) -> ShiftReport:
        """Mutate *tasks* **in-place** according to epoch-dependent shift.

        Returns a :class:`ShiftReport` summarising what changed.
        """
        rng = np.random.RandomState(self._shift_seed(epoch))

        noise_mag = self._noise_magnitude(epoch)
        ctx_scale = self._context_scale(epoch, rng)
        template_rot = epoch % 6  # rotate through 6 templates

        mutated = 0
        for task in tasks:
            if rng.random() < self._mutation_probability(epoch):
                self._mutate_task(task, noise_mag, ctx_scale, rng)
                mutated += 1

        return ShiftReport(
            epoch=epoch,
            noise_magnitude=noise_mag,
            context_scale_factor=ctx_scale,
            template_rotation=template_rot,
            num_tasks_mutated=mutated,
        )

    # ── shift parameter schedules ───────────────────────────────────

    def _noise_magnitude(self, epoch: int) -> float:
        """Noise grows sub-linearly with epoch."""
        return 0.05 + 0.02 * np.sqrt(epoch)

    def _context_scale(self, epoch: int, rng: np.random.RandomState) -> float:
        """Random context length scaling factor ∈ [0.7, 1.4]."""
        return float(rng.uniform(0.7, 1.0 + 0.04 * epoch))

    def _mutation_probability(self, epoch: int) -> float:
        """Fraction of tasks that undergo mutation."""
        return min(0.3 + 0.05 * epoch, 0.9)

    # ── mutation logic ──────────────────────────────────────────────

    def _mutate_task(
        self,
        task: Task,
        noise_mag: float,
        ctx_scale: float,
        rng: np.random.RandomState,
    ) -> None:
        """Apply noise to ground truth and rescale context length."""
        # 1. Inject Gaussian noise into ground truth
        noise = rng.randn(*task.ground_truth.shape) * noise_mag
        perturbed = task.ground_truth + noise
        perturbed = np.clip(perturbed, 0.0, None)
        perturbed /= perturbed.sum() + 1e-12  # re-normalise
        task.ground_truth = perturbed

        # 2. Scale context length
        task.context_length = max(32, int(task.context_length * ctx_scale))

        # 3. Update difficulty slightly
        task.difficulty = min(task.difficulty + noise_mag * 0.1, 1.0)

    # ── helpers ─────────────────────────────────────────────────────

    def _shift_seed(self, epoch: int) -> int:
        raw = f"shift:{self.base_seed}:{epoch}"
        return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)
