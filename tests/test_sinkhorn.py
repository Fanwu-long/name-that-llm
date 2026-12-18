"""Unit tests for Entropic Optimal Transport / Sinkhorn-Knopp macro-recall balancing."""
from __future__ import annotations

import unittest

import numpy as np

from llm_forensics.calibration.sinkhorn import sinkhorn_balance, sinkhorn_log_blend


class TestSinkhorn(unittest.TestCase):
    def test_sinkhorn_balance_uniform_prior_convergence(self) -> None:
        rng = np.random.default_rng(123)
        logits = rng.normal(0.0, 1.0, size=(180, 18))
        # Inject strong class skew favoring later classes
        logits += np.linspace(-2.0, 2.0, 18)[None, :]
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)

        uniform = np.full(18, 1.0 / 18.0)
        l1_before = float(np.abs(probs.mean(axis=0) - uniform).sum())
        balanced = sinkhorn_balance(probs, target_prior=uniform, iters=100, damping=0.15)
        l1_after = float(np.abs(balanced.mean(axis=0) - uniform).sum())

        self.assertEqual(balanced.shape, probs.shape)
        self.assertTrue(np.isfinite(balanced).all())
        self.assertTrue(np.all(balanced >= 0.0))
        np.testing.assert_allclose(balanced.sum(axis=1), np.ones(180), atol=1e-10)
        self.assertLess(l1_after, 1e-4)
        self.assertLess(l1_after, l1_before * 0.01)

    def test_sinkhorn_balance_nonuniform_prior(self) -> None:
        rng = np.random.default_rng(9)
        raw = rng.dirichlet(np.ones(4), size=80)
        target = np.array([0.1, 0.2, 0.3, 0.4])
        balanced = sinkhorn_balance(raw, target_prior=target, iters=120, damping=0.1)
        np.testing.assert_allclose(balanced.sum(axis=1), np.ones(80), atol=1e-10)
        np.testing.assert_allclose(balanced.mean(axis=0), target, atol=1e-4)

    def test_sinkhorn_log_blend_outputs_finite_scores(self) -> None:
        rng = np.random.default_rng(5)
        probs = rng.dirichlet(np.ones(6), size=36)
        scores = sinkhorn_log_blend(probs, alpha=0.30, prior_mix=0.35, iters=80, damping=0.15)
        self.assertEqual(scores.shape, probs.shape)
        self.assertTrue(np.isfinite(scores).all())
        # alpha=0 must recover exact log(probs + eps)
        raw_scores = sinkhorn_log_blend(probs, alpha=0.0)
        np.testing.assert_allclose(raw_scores, np.log(probs + 1e-12), atol=1e-10)

    def test_sinkhorn_rejects_invalid_arguments(self) -> None:
        valid = np.array([[0.7, 0.3], [0.4, 0.6]])
        with self.assertRaises(ValueError):
            sinkhorn_balance(valid, iters=0)
        with self.assertRaises(ValueError):
            sinkhorn_balance(valid, damping=1.0)
        with self.assertRaises(ValueError):
            sinkhorn_balance(valid, damping=-0.1)
        with self.assertRaises(ValueError):
            sinkhorn_balance(np.array([[0.5, -0.1], [0.5, 0.5]]))
        with self.assertRaises(ValueError):
            sinkhorn_balance(valid, target_prior=np.array([0.5, 0.5, 0.5]))
        with self.assertRaises(ValueError):
            sinkhorn_balance(valid, target_prior=np.array([1.0, 0.0]))


if __name__ == "__main__":
    unittest.main()
