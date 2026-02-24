"""
TAU Subnet — Task Generator
=============================

Generates deterministic evaluation tasks parameterised by epoch number.
Every task is seeded so that any validator anywhere can independently
reproduce the exact same task set for a given epoch.

Task anatomy
------------
Each task is a dictionary containing:
    - task_id:        Unique deterministic identifier
    - epoch:          Epoch the task belongs to
    - category:       Integer category label (0 .. num_categories-1)
    - difficulty:     Float in [0, 1]
    - context_length: Token-count for the prompt context
    - prompt:         Synthetic prompt string
    - ground_truth:   Deterministic expected answer vector
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Any

import numpy as np

from tau.config import SubnetConfig, DEFAULT_CONFIG


# ── Prompt templates (rotated by epoch to simulate distribution shift) ──
_PROMPT_TEMPLATES: List[str] = [
    "Classify the following passage into the correct category: {context}",
    "Given the context below, predict the next logical statement: {context}",
    "Summarise the key argument presented in: {context}",
    "Evaluate the factual accuracy of the claim: {context}",
    "Determine the sentiment expressed in: {context}",
    "Extract the primary entity from: {context}",
]


@dataclass
class Task:
    """A single evaluation task issued to miners."""
    task_id: str
    epoch: int
    category: int
    difficulty: float
    context_length: int
    prompt: str
    ground_truth: np.ndarray = field(repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "epoch": self.epoch,
            "category": self.category,
            "difficulty": self.difficulty,
            "context_length": self.context_length,
            "prompt": self.prompt,
            "ground_truth": self.ground_truth.tolist(),
        }


class TaskGenerator:
    """Deterministic, epoch-aware task factory.

    Parameters
    ----------
    config : SubnetConfig
        Global subnet configuration (uses ``task`` sub-config).
    """

    def __init__(self, config: SubnetConfig = DEFAULT_CONFIG) -> None:
        self.cfg = config.task
        self.base_seed = config.seed

    # ── public API ──────────────────────────────────────────────────

    def generate_epoch_tasks(self, epoch: int) -> List[Task]:
        """Return a full batch of tasks for the given *epoch*.

        The random state is derived solely from ``(base_seed, epoch)``
        so the output is perfectly reproducible.
        """
        rng = np.random.RandomState(self._epoch_seed(epoch))
        difficulty = self._epoch_difficulty(epoch)
        tasks: List[Task] = []

        for idx in range(self.cfg.tasks_per_epoch):
            task = self._build_task(epoch, idx, difficulty, rng)
            tasks.append(task)

        return tasks

    # ── internals ───────────────────────────────────────────────────

    def _epoch_seed(self, epoch: int) -> int:
        """Derive a deterministic seed from base seed + epoch."""
        raw = f"{self.base_seed}:{epoch}"
        return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)

    def _epoch_difficulty(self, epoch: int) -> float:
        """Linearly scale difficulty, capped at max."""
        d = self.cfg.base_difficulty + epoch * self.cfg.difficulty_increment
        return min(d, self.cfg.max_difficulty)

    def _build_task(
        self,
        epoch: int,
        idx: int,
        difficulty: float,
        rng: np.random.RandomState,
    ) -> Task:
        task_id = hashlib.sha256(
            f"{self.base_seed}:{epoch}:{idx}".encode()
        ).hexdigest()[:16]

        category = rng.randint(0, self.cfg.num_categories)
        ctx_len = int(rng.choice(self.cfg.context_lengths))

        # Rotate template by epoch to simulate distribution shift
        template_idx = (epoch + idx) % len(_PROMPT_TEMPLATES)
        context_tokens = " ".join(
            [f"tok_{rng.randint(0, 10000)}" for _ in range(ctx_len)]
        )
        prompt = _PROMPT_TEMPLATES[template_idx].format(context=context_tokens)

        # Ground truth: a probability vector over categories, softmax-style
        logits = rng.randn(self.cfg.num_categories) * difficulty
        exp_logits = np.exp(logits - logits.max())
        ground_truth = exp_logits / exp_logits.sum()

        return Task(
            task_id=task_id,
            epoch=epoch,
            category=category,
            difficulty=difficulty,
            context_length=ctx_len,
            prompt=prompt,
            ground_truth=ground_truth,
        )
