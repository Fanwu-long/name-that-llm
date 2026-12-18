"""Unit tests for Class-Tagged Discriminative LM features, head inference, LoRA merge & dedup."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from llm_forensics.readers.class_tagged_lm import (
    GEMINI4_AUTHORS,
    TrainConfig,
    deduplicate_external_panels,
    extract_tag_diff_features,
    head_predict_proba,
    merge_lora_weights,
)


class _DummyLinear:
    def __init__(self, weight: np.ndarray) -> None:
        self.weight = weight.copy()


class _DummyModel:
    def __init__(self, layers: dict[str, _DummyLinear]) -> None:
        self._layers = layers

    def named_modules(self):
        yield "", self
        for name, mod in self._layers.items():
            yield name, mod


class TestClassTaggedLM(unittest.TestCase):
    def test_extract_tag_diff_features_exact_54_and_shift_invariant(self) -> None:
        rng = np.random.default_rng(7)
        lp = rng.normal(-2.5, 0.4, size=(4, 128))
        lp[1] += 0.60

        f1 = extract_tag_diff_features(lp)
        self.assertEqual(f1.shape, (54,))
        self.assertEqual(f1.dtype, np.float64)
        self.assertTrue(np.isfinite(f1).all())

        # Adding arbitrary per-token baseline offset must leave all 54 features invariant
        token_offset = rng.normal(0.0, 5.0, size=(1, 128))
        f2 = extract_tag_diff_features(lp + token_offset)
        np.testing.assert_allclose(f1, f2, atol=1e-10, rtol=1e-10)

        # Class 1 was boosted, so its win-rate (feature index 1*12 + 11) must dominate all classes
        win_rates = [f1[c * 12 + 11] for c in range(4)]
        self.assertEqual(int(np.argmax(win_rates)), 1)
        self.assertGreater(win_rates[1], 0.5)
        # Pair (0, 1) t-stat is at index 48; since lp[0] < lp[1], it must be negative
        self.assertLess(f1[48], 0.0)

    def test_extract_tag_diff_features_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            extract_tag_diff_features(np.zeros((4,)))
        with self.assertRaises(ValueError):
            extract_tag_diff_features(np.zeros((1, 20)))
        with self.assertRaises(ValueError):
            extract_tag_diff_features(np.zeros((4, 1)))
        bad = np.zeros((4, 16))
        bad[0, 3] = np.nan
        with self.assertRaises(ValueError):
            extract_tag_diff_features(bad)

    def test_head_predict_proba_single_and_batch(self) -> None:
        head = {
            "mean": [0.0, 1.0, -1.0],
            "scale": [1.0, 2.0, 0.5],
            "coef": [
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.0, 0.0, 2.0],
            ],
            "intercept": [0.0, 0.0, 0.0],
        }
        p_single = head_predict_proba(np.array([3.0, 1.0, -1.0]), head)
        self.assertEqual(p_single.shape, (1, 3))
        self.assertAlmostEqual(float(p_single.sum()), 1.0, places=12)
        self.assertEqual(int(p_single.argmax(axis=1)[0]), 0)

        batch = np.array([[3.0, 1.0, -1.0], [0.0, 7.0, -1.0], [0.0, 1.0, 1.0]])
        p_batch = head_predict_proba(batch, head)
        self.assertEqual(p_batch.shape, (3, 3))
        np.testing.assert_allclose(p_batch.sum(axis=1), np.ones(3), atol=1e-12)
        np.testing.assert_array_equal(p_batch.argmax(axis=1), np.array([0, 1, 2]))

    def test_head_predict_proba_rejects_bad_head_or_dim(self) -> None:
        with self.assertRaises(ValueError):
            head_predict_proba(np.zeros((2, 3)), {"mean": [0, 0, 0]})
        head = {
            "mean": [0.0, 0.0],
            "scale": [1.0, 1.0],
            "coef": [[1.0, 0.0], [0.0, 1.0]],
            "intercept": [0.0, 0.0],
        }
        with self.assertRaises(ValueError):
            head_predict_proba(np.zeros((2, 3)), head)

    def test_merge_lora_weights_exact_math(self) -> None:
        w0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        a = np.array([[0.5, -0.5, 1.0], [1.0, 0.0, -1.0]], dtype=np.float32)  # (r=2, in=3)
        b = np.array([[2.0, -1.0], [0.5, 3.0]], dtype=np.float32)  # (out=2, r=2)
        model = _DummyModel({"layers.0.q_proj": _DummyLinear(w0)})
        adapter = {"layers.0.q_proj.lora_A": a, "layers.0.q_proj.lora_B": b}

        n_merged = merge_lora_weights(model, adapter, scale=2.0)
        self.assertEqual(n_merged, 1)
        expected = (w0.astype(np.float64) + 2.0 * (b.astype(np.float64) @ a.astype(np.float64))).astype(
            np.float32
        )
        np.testing.assert_allclose(model._layers["layers.0.q_proj"].weight, expected, atol=1e-6)

    def test_deduplicate_external_panels_drops_leaked_prompt_groups(self) -> None:
        official_train = [
            "Quantum entanglement allows distant particles to exhibit correlated measurement outcomes across space."
        ]
        rows = []
        # Panel 1: leaked (near-identical to official_train) -> entire group must be dropped
        for i, m in enumerate(GEMINI4_AUTHORS):
            txt = (
                "Quantum entanglement allows distant particles to exhibit correlated measurement outcomes across space and time."
                if i == 0
                else f"Completely distinct clean response {i} discussing solar eclipses and lunar shadows in detail."
            )
            rows.append({"src": "ext", "prompt_key": "p_leaked", "model": m, "text": txt})
        # Panels 2 & 3: clean complete 4-way panels
        for pk in ("p_clean_1", "p_clean_2", "p_clean_3"):
            for i, m in enumerate(GEMINI4_AUTHORS):
                rows.append(
                    {
                        "src": "ext",
                        "prompt_key": pk,
                        "model": m,
                        "text": f"Panel {pk} author {i} explains sourdough fermentation biochemistry and wild yeast ecology thoroughly.",
                    }
                )
        pool_df = pd.DataFrame(rows)
        tr_df, val_df, stats = deduplicate_external_panels(
            pool_df, official_train, cosine_threshold=0.70, min_chars=30, seed=42
        )
        self.assertEqual(stats["dropped_leaked_groups"], 1)
        self.assertEqual(stats["complete_panels"], 3)
        all_keys = set(tr_df["prompt_key"]).union(set(val_df["prompt_key"]))
        self.assertNotIn("p_leaked", all_keys)
        self.assertEqual(len(tr_df) + len(val_df), 12)

    def test_train_config_defaults(self) -> None:
        cfg = TrainConfig()
        self.assertEqual(cfg.lora_scale, 2.0)
        self.assertEqual(len(cfg.authors), 4)
        as_dict = cfg.to_dict()
        self.assertEqual(as_dict["lora_r"], 16)


if __name__ == "__main__":
    unittest.main()
