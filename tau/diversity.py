"""
TAU Subnet — Output Diversity Enforcement
===========================================

Detects and penalises miners whose outputs are too similar to one
another, discouraging collusion and copy-paste strategies.

Diversity factor for miner *i*:

    DiversityFactor_i = 1.0 − penalty_scale · max(0, sim_max − threshold)

Where sim_max is the highest cosine similarity between miner i's
flattened output and any other miner's flattened output.
"""

from __future__ import annotations

from typing import List, Dict, Tuple

import numpy as np

from tau.config import DiversityConfig, DEFAULT_CONFIG
from tau.miner import MinerResponse


def _flatten_responses(responses: List[MinerResponse]) -> np.ndarray:
    """Stack all prediction vectors into a single flat vector."""
    if not responses:
        return np.zeros(1)
    return np.concatenate([r.prediction for r in responses])


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    dot = np.dot(a, b)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(dot / denom)


def compute_diversity_factors(
    all_responses: Dict[int, List[MinerResponse]],
    config: DiversityConfig = DEFAULT_CONFIG.diversity,
) -> Dict[int, float]:
    """Compute a diversity factor ∈ (0, 1] for every miner.

    Parameters
    ----------
    all_responses : dict[int, list[MinerResponse]]
        Mapping from miner UID → list of responses for the epoch.

    Returns
    -------
    dict[int, float]
        Miner UID → diversity factor.
    """
    uids = sorted(all_responses.keys())
    flat_vectors: Dict[int, np.ndarray] = {
        uid: _flatten_responses(resps) for uid, resps in all_responses.items()
    }

    factors: Dict[int, float] = {}
    for uid in uids:
        max_sim = 0.0
        for other_uid in uids:
            if other_uid == uid:
                continue
            sim = cosine_similarity(flat_vectors[uid], flat_vectors[other_uid])
            max_sim = max(max_sim, sim)

        # Penalty only activates above threshold
        excess = max(0.0, max_sim - config.similarity_threshold)
        penalty = config.penalty_scale * excess / (1.0 - config.similarity_threshold + 1e-12)
        factors[uid] = float(np.clip(1.0 - penalty, 0.0, 1.0))

    return factors


def detect_collusion_pairs(
    all_responses: Dict[int, List[MinerResponse]],
    threshold: float = 0.92,
) -> List[Tuple[int, int, float]]:
    """Return pairs of miners whose output similarity exceeds *threshold*.

    Returns list of ``(uid_a, uid_b, similarity)``.
    """
    uids = sorted(all_responses.keys())
    flat_vectors = {
        uid: _flatten_responses(resps) for uid, resps in all_responses.items()
    }
    pairs: List[Tuple[int, int, float]] = []
    for i, uid_a in enumerate(uids):
        for uid_b in uids[i + 1:]:
            sim = cosine_similarity(flat_vectors[uid_a], flat_vectors[uid_b])
            if sim >= threshold:
                pairs.append((uid_a, uid_b, sim))
    return pairs
