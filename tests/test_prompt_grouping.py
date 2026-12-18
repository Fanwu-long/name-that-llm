"""Unit tests for injective prompt-group DP, group recovery, and paired Fisher LDA contrast."""
from __future__ import annotations

import itertools
import unittest

import numpy as np

from llm_forensics.calibration.prompt_grouping import (
    fit_paired_contrast,
    recover_prompt_groups,
    solve_injective_group,
)


class TestPromptGrouping(unittest.TestCase):
    def test_solve_injective_group_matches_bruteforce_optimum(self) -> None:
        rng = np.random.default_rng(42)
        lp = -rng.uniform(0.1, 3.0, size=(5, 6))
        assigned, score = solve_injective_group(lp)

        self.assertEqual(assigned.shape, (5,))
        self.assertEqual(len(set(assigned.tolist())), 5)

        best_bf = -np.inf
        for perm in itertools.permutations(range(6), 5):
            val = sum(lp[i, perm[i]] for i in range(5))
            if val > best_bf:
                best_bf = val
        self.assertAlmostEqual(score, float(best_bf), places=10)

    def test_solve_injective_group_overflow_guard_and_mode(self) -> None:
        lp = np.log(np.array([[0.8, 0.2], [0.7, 0.3], [0.1, 0.9]]))
        with self.assertRaises(ValueError):
            solve_injective_group(lp, allow_overflow=False)

        assigned, score = solve_injective_group(lp, allow_overflow=True)
        self.assertEqual(assigned.shape, (3,))
        self.assertTrue(np.isfinite(score))
        self.assertEqual(int(assigned[2]), 1)

    def test_recover_prompt_groups_separates_distinct_topics(self) -> None:
        topics = [
            "volcano lava magma basalt eruption geology tectonic plates crust",
            "beethoven symphony violin cello orchestra concerto sonata harmony",
            "compiler parser bytecode abstract syntax tree registers optimization",
        ]
        texts = [f"{t} variant {k}" for t in topics for k in range(4)]
        groups = recover_prompt_groups(texts, n_classes=4, k_factor=1.0)
        self.assertEqual(sum(len(g) for g in groups), len(texts))
        # Each recovered cluster should be topically pure
        for g in groups:
            topic_ids = {idx // 4 for idx in g}
            self.assertEqual(len(topic_ids), 1)

    def test_fit_paired_contrast_cancels_large_prompt_nuisance(self) -> None:
        rng = np.random.default_rng(99)
        dim = 12
        true_dir = np.zeros(dim)
        true_dir[0] = 1.0
        true_dir[1] = -0.5
        true_dir /= np.linalg.norm(true_dir)

        embs = []
        y = []
        pids = []
        for p in range(60):
            # Massive topical prompt shift (10x larger than author signal!)
            prompt_shift = rng.normal(0.0, 10.0, size=dim)
            xa = prompt_shift - 0.8 * true_dir + rng.normal(0.0, 0.15, size=dim)
            xb = prompt_shift + 0.8 * true_dir + rng.normal(0.0, 0.15, size=dim)
            embs.extend([xa, xb])
            y.extend([2, 3])
            pids.extend([p, p])

        model = fit_paired_contrast(np.asarray(embs), y, pids, class_a=2, class_b=3, reg=0.15)
        self.assertEqual(model.n_pairs, 60)
        self.assertAlmostEqual(float(np.linalg.norm(model.direction)), 1.0, places=10)
        # Cosine alignment with planted true sibling direction should be near 1.0
        cosine = float(model.direction @ true_dir)
        self.assertGreater(cosine, 0.95)

        # On a new prompt with a fresh huge topical shift, pair scoring must be strongly positive
        new_shift = rng.normal(0.0, 20.0, size=dim)
        new_a = new_shift - 0.8 * true_dir
        new_b = new_shift + 0.8 * true_dir
        self.assertGreater(model.score_pair(new_a, new_b), 1.0)
        self.assertLess(model.score_pair(new_b, new_a), -1.0)

        mean_emb = np.mean(embs, axis=0)
        probs = model.predict_proba(np.stack([mean_emb - true_dir, mean_emb + true_dir]))
        self.assertEqual(probs.shape, (2, 2))
        self.assertGreater(probs[0, 0], 0.5)
        self.assertGreater(probs[1, 1], 0.5)


if __name__ == "__main__":
    unittest.main()
