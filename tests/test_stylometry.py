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


class TestV2OrthogonalStylometryAndInspect(unittest.TestCase):
    def test_22d_typography_features_and_inspect_report(self) -> None:
        from llm_forensics.readers.stylometry import (
            TYPOGRAPHY_22D_NAMES,
            extract_22d_typography_dict,
            extract_22d_typography_matrix,
            inspect_passage_forensics,
        )

        sample = (
            "## Summary\n\n"
            "- **Point one** : notice \u201ccurly quotes\u201d and em\u2014dash!\n"
            "- `inline_code` and ```python\nprint(1)\n```\n"
        )
        d = extract_22d_typography_dict(sample)
        self.assertEqual(len(d), 22)
        self.assertEqual(tuple(d.keys()), TYPOGRAPHY_22D_NAMES)
        self.assertGreater(d["md_heading_rate"], 0.0)
        self.assertGreater(d["md_bullet_rate"], 0.0)
        self.assertGreater(d["md_bold_rate"], 0.0)
        self.assertGreater(d["md_code_fence_rate"], 0.0)
        self.assertGreater(d["em_dash"], 0.0)
        self.assertGreater(d["curly_quotes"], 0.0)

        mat = extract_22d_typography_matrix([sample, "Plain text."])
        self.assertEqual(mat.shape, (2, 22))
        self.assertTrue(np.isfinite(mat).all())

        rep = inspect_passage_forensics(sample)
        self.assertEqual(rep["feature_dim"], 22)
        self.assertGreaterEqual(len(rep["triggered_signals"]), 3)

    def test_orthogonal_stylometry_classifier_save_load_and_mass_conservation(self) -> None:
        from pathlib import Path
        import tempfile
        from llm_forensics.readers.stylometry import OrthogonalStylometryClassifier

        labels = ("gemini-3.7-flash", "gemini-3.8-flash", "gpt-5.5", "claude-opus-5")
        texts = [
            f"Topic {i}: concise direct point \u2014 brief answer {i}." for i in range(10)
        ] + [
            f"## Topic {i}\n\n- **Structured detail** : \u201cnuance\u201d item {i}!" for i in range(10)
        ] + [
            f"1. Step {i}: straightforward plain ascii guide {i}." for i in range(10)
        ] + [
            f"Thoughtful essay {i}; carefully balanced prose without markdown {i}." for i in range(10)
        ]
        y = [0] * 10 + [1] * 10 + [2] * 10 + [3] * 10

        clf = OrthogonalStylometryClassifier(max_char_features=5000, max_word_features=2000).fit(texts, y, labels)
        queries = [
            "Fresh prompt: concise direct point \u2014 brief answer.",
            "## Fresh prompt\n\n- **Structured detail** : \u201cnuance\u201d item!",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ortho_e05.pkl"
            clf.save(p)
            loaded = OrthogonalStylometryClassifier.load(p)
            probs = loaded.predict_proba(queries)
            self.assertEqual(probs.shape, (2, 4))
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
            self.assertEqual(int(probs[0].argmax()), 0)
            self.assertEqual(int(probs[1].argmax()), 1)

            base_logits = np.array([[-0.5, -0.5, -2.5, -3.0], [-0.5, -0.5, -2.5, -3.0]], dtype=np.float64)
            fused = loaded.apply_family_preserving_residual(base_logits, queries, blend_weight=0.35)
            # Family mass across Gemini columns [0, 1] strictly preserved
            np.testing.assert_allclose(
                logsumexp(fused[:, [0, 1]], axis=1),
                logsumexp(base_logits[:, [0, 1]], axis=1),
                atol=1e-8,
            )
            np.testing.assert_array_equal(fused[:, [0, 1]].argmax(axis=1), np.array([0, 1]))

    def test_cli_inspect_subcommand(self) -> None:
        from llm_forensics.cli import main as cli_main
        import io
        from contextlib import redirect_stdout
        import json

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["inspect", "--text", "## Title\n\n- **Bold** \u2014 test!"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["feature_dim"], 22)
        self.assertGreater(out["features_22d"]["md_heading_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
