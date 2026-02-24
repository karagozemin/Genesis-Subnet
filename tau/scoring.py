"""
TAU Subnet — Deterministic Scoring Engine
===========================================

Implements the composite scoring formula:

    Score_i = α · Accuracy_i
            + β · Robustness_i
            + γ · Consistency_i
            − δ · OverconfidencePenalty_i

All computations are pure functions of inputs — no hidden state,
no randomness — so every validator produces the same scores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict

import numpy as np

from tau.config import ScoringWeights, DEFAULT_CONFIG
from tau.miner import MinerResponse
from tau.task_generator import Task


@dataclass
class ScoreBreakdown:
    """Detailed per-miner score breakdown for a single epoch."""
    miner_uid: int
    accuracy: float
    robustness: float
    consistency: float
    overconfidence_penalty: float
    composite: float


# ── Component scorers ───────────────────────────────────────────────


def accuracy_score(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> float:
    """1 − normalised L2 distance between prediction and ground truth.

    Returns a value in [0, 1] where 1 is perfect.
    """
    dist = np.linalg.norm(prediction - ground_truth)
    max_dist = np.sqrt(2.0)  # max possible for unit simplexes
    return float(max(0.0, 1.0 - dist / max_dist))


def robustness_score(
    base_accuracy: float,
    shifted_accuracy: float,
) -> float:
    """Measures how well accuracy holds up under distribution shift.

    Returns 1.0 if no degradation, 0.0 if complete collapse.
    """
    if base_accuracy < 1e-8:
        return 0.0
    ratio = shifted_accuracy / (base_accuracy + 1e-12)
    return float(np.clip(ratio, 0.0, 1.0))


def consistency_score(accuracies: List[float]) -> float:
    """Inverse of variance across a set of per-task accuracies.

    Low variance → high consistency (close to 1.0).
    """
    if len(accuracies) < 2:
        return 1.0
    var = float(np.var(accuracies))
    return float(1.0 / (1.0 + 10.0 * var))  # scaled sigmoid-ish


def overconfidence_penalty(
    confidence: float,
    actual_accuracy: float,
) -> float:
    """Penalty when self-reported confidence exceeds actual accuracy.

    penalty = max(0, confidence − accuracy) ** 2
    """
    gap = confidence - actual_accuracy
    if gap <= 0:
        return 0.0
    return float(gap ** 2)


# ── Composite scorer ───────────────────────────────────────────────


def compute_composite_score(
    acc: float,
    rob: float,
    con: float,
    oc_penalty: float,
    weights: ScoringWeights = DEFAULT_CONFIG.scoring,
) -> float:
    """Combine component scores into a single scalar.

    Score_i = α·acc + β·rob + γ·con − δ·oc_penalty
    Clamped to [0, 1].
    """
    raw = (
        weights.alpha * acc
        + weights.beta * rob
        + weights.gamma * con
        - weights.delta * oc_penalty
    )
    return float(np.clip(raw, 0.0, 1.0))


def score_miner_epoch(
    miner_uid: int,
    responses: List[MinerResponse],
    tasks: List[Task],
    shifted_tasks: List[Task],
    weights: ScoringWeights = DEFAULT_CONFIG.scoring,
) -> ScoreBreakdown:
    """Score a single miner across all tasks in an epoch.

    Parameters
    ----------
    responses : list[MinerResponse]
        The miner's responses (one per task).
    tasks : list[Task]
        Original (unshifted) tasks.
    shifted_tasks : list[Task]
        Tasks after distribution shift.
    """
    task_map = {t.task_id: t for t in tasks}
    shifted_map = {t.task_id: t for t in shifted_tasks}

    accs_base: List[float] = []
    accs_shifted: List[float] = []
    confidences: List[float] = []

    for resp in responses:
        gt_base = task_map[resp.task_id].ground_truth
        gt_shifted = shifted_map[resp.task_id].ground_truth

        a_base = accuracy_score(resp.prediction, gt_base)
        a_shifted = accuracy_score(resp.prediction, gt_shifted)

        accs_base.append(a_base)
        accs_shifted.append(a_shifted)
        confidences.append(resp.confidence)

    avg_acc = float(np.mean(accs_base)) if accs_base else 0.0
    avg_acc_shifted = float(np.mean(accs_shifted)) if accs_shifted else 0.0
    avg_conf = float(np.mean(confidences)) if confidences else 0.0

    rob = robustness_score(avg_acc, avg_acc_shifted)
    con = consistency_score(accs_base)
    oc = overconfidence_penalty(avg_conf, avg_acc)

    composite = compute_composite_score(avg_acc, rob, con, oc, weights)

    return ScoreBreakdown(
        miner_uid=miner_uid,
        accuracy=avg_acc,
        robustness=rob,
        consistency=con,
        overconfidence_penalty=oc,
        composite=composite,
    )
