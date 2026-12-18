"""Unit tests for typographic invariant detection and StyleGrams residual stylometry."""
from __future__ import annotations

import unittest

import numpy as np
from scipy.special import logsumexp

from llm_forensics.readers.stylometry import (
    TYPOGRAPHIC_FEATURES,
    StyleGrams,
    detect_typographic_invariants,
    extract_typographic_matrix,
)


class TestStylometry(unittest.TestCase):
    def test_detect_typographic_invariants_exact_signals(self) -> None:
        plain = "Standard ASCII prose with normal punctuation: no curly quotes, no em dashes."
        d_plain = detect_typographic_invariants(plain)
        self.assertEqual(tuple(d_plain.keys()), TYPOGRAPHIC_FEATURES)
        self.assertEqual(d_plain["spaced_punct"], 0.0)
        self.assertEqual(d_plain["curly_quotes"], 0.0)
        self.assertEqual(d_plain["em_dash"], 0.0)

        stylized = "Bonjour ! Voici un exemple : \u201ccurly\u201d et un tiret \u2014 clair ?"
        d_style = detect_typographic_invariants(stylized)
        self.assertGreater(d_style["spaced_punct"], 0.0)
        self.assertGreater(d_style["curly_quotes"], 0.0)
        self.assertGreater(d_style["em_dash"], 0.0)

        mat = extract_typographic_matrix([plain, stylized])
        self.assertEqual(mat.shape, (2, 3))
        np.testing.assert_array_equal(mat[0], np.zeros(3))
        self.assertTrue(np.all(mat[1] > 0.0))

    def test_stylegrams_disambiguates_siblings_and_conserves_family_mass(self) -> None:
        labels = [
            "gemini-3.7-flash",
            "gemini-3.8-flash",
            "gpt-5.6-luna",
            "gpt-5.6-sol",
            "kimi-k3",
        ]
        texts: list[str] = []
        y: list[int] = []
        groups: list[int] = []

        for g in range(10):
            # Gemini 3.7 vs 3.8: distinct typographic & lexical cues
            texts.append(f"Prompt {g}: Carefully consider this point \u2014 it is concise and direct.")
            y.append(0)
            groups.append(g)

            texts.append(f"Prompt {g} : In summary, \u201cstructured nuance\u201d reveals additional detail !")
            y.append(1)
            groups.append(g)

            # GPT luna vs sol
            texts.append(f"Topic {g}: First, observe the modular mechanism step by step.")
            y.append(2)
            groups.append(g)

            texts.append(f"Topic {g}: Notably, the overarching architecture harmonizes both layers.")
            y.append(3)
            groups.append(g)

            # Singleton family (kimi) should not be fitted for intra-family residual
            texts.append(f"Topic {g}: Independent single-member baseline output.")
            y.append(4)
            groups.append(g)

        sg = StyleGrams(max_alpha=0.25, margin_threshold=0.80, C=1.0).fit(
            texts, y, labels, groups=groups, n_splits=5
        )
        self.assertIn("gemini", sg.fitted_families)
        self.assertIn("gpt", sg.fitted_families)
        self.assertNotIn("kimi", sg.fitted_families)

        # Query samples with ambiguous baseline logits within Gemini
        query_texts = [
            "New prompt: Carefully consider this point \u2014 it is concise and direct.",
            "New prompt : In summary, \u201cstructured nuance\u201d reveals additional detail !",
        ]
        gem_probs = sg.predict_family_proba("gemini", query_texts)
        self.assertEqual(gem_probs.shape, (2, 2))
        self.assertGreater(gem_probs[0, 0], 0.5)
        self.assertGreater(gem_probs[1, 1], 0.5)

        base_logits = np.array(
            [
                [-0.50, -0.49, -3.0, -3.0, -4.0],
                [-0.49, -0.50, -3.0, -3.0, -4.0],
            ],
            dtype=np.float64,
        )
        updated, diag = sg.apply_residual(base_logits, query_texts)

        # Family log-probability mass MUST be strictly conserved
        np.testing.assert_allclose(
            logsumexp(updated[:, [0, 1]], axis=1),
            logsumexp(base_logits[:, [0, 1]], axis=1),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            logsumexp(updated[:, [2, 3]], axis=1),
            logsumexp(base_logits[:, [2, 3]], axis=1),
            atol=1e-8,
        )
        # Singleton column must be untouched
        np.testing.assert_allclose(updated[:, 4], base_logits[:, 4], atol=1e-12)
        # Disputed Gemini siblings should be flipped to their true identities
        np.testing.assert_array_equal(updated[:, [0, 1]].argmax(axis=1), np.array([0, 1]))
        self.assertGreater(diag["gemini"]["reliability"], 0.0)


if __name__ == "__main__":
    unittest.main()
