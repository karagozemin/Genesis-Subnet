"""
TAU Subnet — Scoring Engine Tests
====================================

Deterministic unit tests for the composite scoring formula
and all component scorers.
"""

import unittest
import numpy as np

from tau.config import ScoringWeights, DEFAULT_CONFIG
from tau.scoring import (
    accuracy_score,
    robustness_score,
    consistency_score,
    overconfidence_penalty,
    compute_composite_score,
    score_miner_epoch,
)
from tau.miner import MinerResponse
from tau.task_generator import Task


class TestAccuracyScore(unittest.TestCase):
    """Tests for accuracy_score()."""

    def test_perfect_match(self):
        gt = np.array([0.5, 0.3, 0.2])
        self.assertAlmostEqual(accuracy_score(gt, gt), 1.0)

    def test_worst_case(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        score = accuracy_score(a, b)
        self.assertGreaterEqual(score, 0.0)
        self.assertLess(score, 0.5)

    def test_partial_match(self):
        gt = np.array([0.6, 0.4])
        pred = np.array([0.5, 0.5])
        score = accuracy_score(pred, gt)
        self.assertGreater(score, 0.8)
        self.assertLess(score, 1.0)

    def test_symmetry(self):
        a = np.array([0.7, 0.2, 0.1])
        b = np.array([0.3, 0.5, 0.2])
        self.assertAlmostEqual(accuracy_score(a, b), accuracy_score(b, a))


class TestRobustnessScore(unittest.TestCase):
    """Tests for robustness_score()."""

    def test_no_degradation(self):
        self.assertAlmostEqual(robustness_score(0.8, 0.8), 1.0)

    def test_full_collapse(self):
        self.assertAlmostEqual(robustness_score(0.8, 0.0), 0.0)

    def test_partial_degradation(self):
        score = robustness_score(0.8, 0.6)
        self.assertAlmostEqual(score, 0.75, places=1)

    def test_zero_base(self):
        self.assertAlmostEqual(robustness_score(0.0, 0.0), 0.0)


class TestConsistencyScore(unittest.TestCase):
    """Tests for consistency_score()."""

    def test_perfect_consistency(self):
        accs = [0.8, 0.8, 0.8, 0.8]
        self.assertAlmostEqual(consistency_score(accs), 1.0)

    def test_high_variance(self):
        accs = [0.1, 0.9, 0.1, 0.9]
        score = consistency_score(accs)
        self.assertLess(score, 0.5)

    def test_single_value(self):
        self.assertAlmostEqual(consistency_score([0.7]), 1.0)

    def test_empty(self):
        # Edge case — no data defaults to perfect
        self.assertAlmostEqual(consistency_score([]), 1.0)


class TestOverconfidencePenalty(unittest.TestCase):
    """Tests for overconfidence_penalty()."""

    def test_no_overconfidence(self):
        self.assertAlmostEqual(overconfidence_penalty(0.7, 0.8), 0.0)

    def test_equal(self):
        self.assertAlmostEqual(overconfidence_penalty(0.8, 0.8), 0.0)

    def test_moderate_overconfidence(self):
        pen = overconfidence_penalty(0.9, 0.7)
        self.assertAlmostEqual(pen, 0.04)  # (0.2)^2

    def test_extreme_overconfidence(self):
        pen = overconfidence_penalty(1.0, 0.0)
        self.assertAlmostEqual(pen, 1.0)


class TestCompositeScore(unittest.TestCase):
    """Tests for compute_composite_score()."""

    def test_perfect_scores(self):
        score = compute_composite_score(1.0, 1.0, 1.0, 0.0)
        # α(0.4)*1 + β(0.25)*1 + γ(0.20)*1 - δ(0.15)*0 = 0.85
        self.assertAlmostEqual(score, 0.85)

    def test_clamped_to_zero(self):
        score = compute_composite_score(0.0, 0.0, 0.0, 5.0)
        self.assertAlmostEqual(score, 0.0)

    def test_clamped_to_one(self):
        score = compute_composite_score(2.0, 2.0, 2.0, 0.0)
        self.assertAlmostEqual(score, 1.0)

    def test_custom_weights(self):
        w = ScoringWeights(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0)
        score = compute_composite_score(0.6, 0.0, 0.0, 0.0, w)
        self.assertAlmostEqual(score, 0.6)


class TestScoreMinerEpoch(unittest.TestCase):
    """Integration test for score_miner_epoch()."""

    def _make_task(self, task_id: str, gt: np.ndarray) -> Task:
        return Task(
            task_id=task_id,
            epoch=0,
            category=0,
            difficulty=0.5,
            context_length=128,
            prompt="test prompt",
            ground_truth=gt,
        )

    def test_honest_miner_scores_well(self):
        gt = np.array([0.5, 0.3, 0.2])
        task = self._make_task("t1", gt)
        shifted = self._make_task("t1", gt + np.array([0.01, -0.005, -0.005]))

        resp = MinerResponse(
            miner_uid=0,
            task_id="t1",
            prediction=gt + np.array([0.02, -0.01, -0.01]),
            confidence=0.7,
        )

        breakdown = score_miner_epoch(
            miner_uid=0,
            responses=[resp],
            tasks=[task],
            shifted_tasks=[shifted],
        )
        self.assertGreater(breakdown.composite, 0.5)
        self.assertEqual(breakdown.miner_uid, 0)


class TestDeterminism(unittest.TestCase):
    """Verify that scoring is perfectly deterministic."""

    def test_same_input_same_output(self):
        gt = np.array([0.4, 0.35, 0.25])
        pred = np.array([0.38, 0.37, 0.25])
        s1 = accuracy_score(pred, gt)
        s2 = accuracy_score(pred, gt)
        self.assertEqual(s1, s2)


if __name__ == "__main__":
    unittest.main()
