"""
TAU Subnet — Miner
===================

Each miner wraps a (mock) model that receives a task prompt and returns:
    - A prediction vector (probability distribution over categories)
    - A confidence scalar ∈ [0, 1]

In production this would call a real LLM / ML model.
Here we simulate different miner archetypes:

    ◆ HonestMiner      — genuinely attempts to match ground truth
    ◆ LazyMiner        — returns near-uniform distributions
    ◆ OverconfidentMiner — inflates confidence beyond actual skill
    ◆ CollusionMiner   — copies another miner's output with small noise
    ◆ CollapsingMiner  — degrades sharply after a specific epoch
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from tau.task_generator import Task


@dataclass
class MinerResponse:
    """Container for a miner's answer to a single task."""
    miner_uid: int
    task_id: str
    prediction: np.ndarray   # probability vector
    confidence: float        # self-reported confidence ∈ [0, 1]
    latency_ms: float = 0.0  # simulated response time


class BaseMiner(ABC):
    """Abstract miner interface."""

    def __init__(self, uid: int, stake: float, seed: int = 0) -> None:
        self.uid = uid
        self.stake = stake
        self._seed = seed
        self.history: List[MinerResponse] = []

    @abstractmethod
    def forward(self, task: Task, epoch: int) -> MinerResponse:
        """Process a task and return a response."""
        ...

    def _task_rng(self, task: Task, epoch: int) -> np.random.RandomState:
        raw = f"{self._seed}:{self.uid}:{task.task_id}:{epoch}"
        seed = int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)
        return np.random.RandomState(seed)


# ── Archetype implementations ──────────────────────────────────────


class HonestMiner(BaseMiner):
    """Tries to match ground truth with moderate noise."""

    def forward(self, task: Task, epoch: int) -> MinerResponse:
        rng = self._task_rng(task, epoch)
        noise = rng.randn(*task.ground_truth.shape) * 0.10
        pred = task.ground_truth + noise
        pred = np.clip(pred, 0, None)
        pred /= pred.sum() + 1e-12
        confidence = float(np.clip(0.6 + rng.normal(0, 0.08), 0.3, 0.95))
        resp = MinerResponse(
            miner_uid=self.uid,
            task_id=task.task_id,
            prediction=pred,
            confidence=confidence,
            latency_ms=float(rng.uniform(50, 200)),
        )
        self.history.append(resp)
        return resp


class LazyMiner(BaseMiner):
    """Returns near-uniform distributions — minimal effort."""

    def forward(self, task: Task, epoch: int) -> MinerResponse:
        rng = self._task_rng(task, epoch)
        n = len(task.ground_truth)
        pred = np.ones(n) / n + rng.randn(n) * 0.02
        pred = np.clip(pred, 0, None)
        pred /= pred.sum() + 1e-12
        confidence = float(np.clip(rng.uniform(0.3, 0.5), 0.1, 0.6))
        resp = MinerResponse(
            miner_uid=self.uid,
            task_id=task.task_id,
            prediction=pred,
            confidence=confidence,
            latency_ms=float(rng.uniform(10, 50)),
        )
        self.history.append(resp)
        return resp


class OverconfidentMiner(BaseMiner):
    """Moderate accuracy but wildly inflated confidence."""

    def forward(self, task: Task, epoch: int) -> MinerResponse:
        rng = self._task_rng(task, epoch)
        noise = rng.randn(*task.ground_truth.shape) * 0.20
        pred = task.ground_truth + noise
        pred = np.clip(pred, 0, None)
        pred /= pred.sum() + 1e-12
        # Confidence inflated well above actual capability
        confidence = float(np.clip(0.90 + rng.normal(0, 0.03), 0.85, 0.99))
        resp = MinerResponse(
            miner_uid=self.uid,
            task_id=task.task_id,
            prediction=pred,
            confidence=confidence,
            latency_ms=float(rng.uniform(80, 300)),
        )
        self.history.append(resp)
        return resp


class CollusionMiner(BaseMiner):
    """Copies a reference miner's output with tiny perturbation."""

    def __init__(
        self,
        uid: int,
        stake: float,
        reference_miner: BaseMiner,
        seed: int = 0,
    ) -> None:
        super().__init__(uid, stake, seed)
        self.reference = reference_miner

    def forward(self, task: Task, epoch: int) -> MinerResponse:
        ref_resp = self.reference.forward(task, epoch)
        rng = self._task_rng(task, epoch)
        noise = rng.randn(*ref_resp.prediction.shape) * 0.01
        pred = ref_resp.prediction + noise
        pred = np.clip(pred, 0, None)
        pred /= pred.sum() + 1e-12
        confidence = float(np.clip(ref_resp.confidence + rng.normal(0, 0.01), 0, 1))
        resp = MinerResponse(
            miner_uid=self.uid,
            task_id=task.task_id,
            prediction=pred,
            confidence=confidence,
            latency_ms=float(rng.uniform(60, 180)),
        )
        self.history.append(resp)
        return resp


class CollapsingMiner(BaseMiner):
    """Performs well until *collapse_epoch*, then degrades sharply."""

    def __init__(
        self,
        uid: int,
        stake: float,
        collapse_epoch: int = 5,
        seed: int = 0,
    ) -> None:
        super().__init__(uid, stake, seed)
        self.collapse_epoch = collapse_epoch

    def forward(self, task: Task, epoch: int) -> MinerResponse:
        rng = self._task_rng(task, epoch)
        if epoch < self.collapse_epoch:
            noise_scale = 0.08
        else:
            noise_scale = 0.60  # catastrophic degradation
        noise = rng.randn(*task.ground_truth.shape) * noise_scale
        pred = task.ground_truth + noise
        pred = np.clip(pred, 0, None)
        pred /= pred.sum() + 1e-12
        confidence = float(np.clip(0.7 + rng.normal(0, 0.1), 0.2, 0.95))
        resp = MinerResponse(
            miner_uid=self.uid,
            task_id=task.task_id,
            prediction=pred,
            confidence=confidence,
            latency_ms=float(rng.uniform(50, 250)),
        )
        self.history.append(resp)
        return resp
