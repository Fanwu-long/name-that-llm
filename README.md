<div align="center">

# Name That LLM · `llm-forensics` Attribution & Spec-Driven Pipeline

**18-Class LLM Authorship Forensics · From an `OOF 0.7365 vs. LB 0.508` Overfitting Trap to a `0.752 → 0.76+` Multi-Reader + Orthogonal Stylometry Stack**

[![Public LB Track](https://img.shields.io/badge/Kaggle_Public_LB-0.730_Verified_%E2%86%92_0.76%2B_Queued-10b981?style=for-the-badge)](experiments/E05_orthogonal_stylometry_27k.json)
[![Competition Playbook](https://img.shields.io/badge/Playbook-Competition_Thinking_%26_Decisions-ec4899?style=for-the-badge)](docs/COMPETITION_THINKING.md)
[![E05 Accepted](https://img.shields.io/badge/E05_ACCEPTED-200k_Stylo_+0.0067_CV_%2F_+0.0117_Gemini--4-38bdf8?style=for-the-badge)](experiments/E05_orthogonal_stylometry_27k.json)
[![Unit Tests](https://img.shields.io/badge/Tests-28%2F28_Passing-6366f1?style=for-the-badge)](tests/)
[![Spec Gate](https://img.shields.io/badge/Spec_Gate-5%2F5_Verified-f59e0b?style=for-the-badge)](WORKFLOW.md)

<br/>

<img src="docs/assets/lb_progression_story.png" alt="Name That LLM Verified Iteration Story" width="100%"/>

*Verified iteration arc across Kaggle Name That LLM (Macro-Averaged Recall / Balanced Accuracy). An early aggressive post-processing pipeline inflated 5-fold OOF to `0.7365` while crashing Public LB to `0.508`—catalyzing our strict [6-Step Spec-Driven Gate](WORKFLOW.md) (`llm-forensics check-specs`), driving a clean climb to `0.730 → 0.752`, catching our honest `E04` negative result before wasting a submission slot, and unlocking our zero-GPU `E05` orthogonal stylometry breakthrough (`#60063497`).*

</div>

---

## 1. Competition Thinking & Personal ML Decision-Making Playbook

> **Read the complete engineering & decision-making playbook:** [**`docs/COMPETITION_THINKING.md`**](docs/COMPETITION_THINKING.md)

Most competition repos only publish the final winning blend and hide every dead end. [**`docs/COMPETITION_THINKING.md`**](docs/COMPETITION_THINKING.md) documents our complete, honest iterative reasoning loop—how we diagnose *which* errors are structurally solvable before touching a GPU, institutionalize negative-result gates, and pivot algorithmically when empirical evidence contradicts a hypothesis:

| Decision | Milestone | Core Diagnostic & Engineering Outcome |
|---|---|---|
| **Decision 1** | [`E01`](experiments/E01_overfit_trap_oof_vs_lb.json) (`REJECTED`) | Autopsied the `OOF 0.7365 vs. LB 0.508` post-processing trap → built machine-enforced 6-step `Spec Gate` (`max_oof_lb_gap <= 0.030`, `GroupKFold(prompt_id)`). |
| **Decision 2** | [`E02`](experiments/E02_multi_reader_0730.json) → [`E03`](experiments/E03_multi_backbone_0752_anchor.json) (`ACCEPTED`) | Shifted from brittle surface heuristics to cross-model token log-likelihood ratios + damped Sinkhorn calibration (`0.730` verified → `0.752` anchor `#60050182`). |
| **Decision 3** | [`prompt_grouping.py`](llm_forensics/calibration/prompt_grouping.py) | Exploited competition structure directly: exact injective prompt-group DP + ATLAS same-prompt sibling contrast. |
| **Decision 4** | 18×18 Forensic Audit | Audited all 2,699 OOF rows on frozen `Qwen3.8-27B` → uncovered that **97.9% of Gemini errors (188/192)** stay inside Gemini-4 (`3.7 vs 3.8` = 99 errors). |
| **Decision 5** | [`E04`](experiments/E04_gemini4_classlm_qlora.json) (`REJECTED`) | **Honest Negative Result Gate Save:** Leak-free RTX 5070 Ti `Qwen3-4B-Base` Class-Tagged QLoRA scored `-0.0011` marginal 18-class OOF → **blocked from Kaggle submission** (and `E05a` `ModernBERT-Large` early-stopped at `0.257`). |
| **Decision 6** | [`E05`](experiments/E05_orthogonal_stylometry_27k.json) (`ACCEPTED` → **Kaggle `#60063497`**) | **Zero-GPU Orthogonal Breakthrough:** 200,022-feature multi-scale `Char(2-5) + Word(1-2) + 22-D` explicit typography trained on `train.csv` + 27k deduplicated (`cos < 0.70`) pool → **`+0.00666` strict nested 5-fold CV**, **`+0.00592` mass-preserving overall / `+0.01167` Gemini-4** over `27B+S+LL` (`14.5 MB` pure-NumPy drop-in, `~2s` CPU!). |

---

## 2. Multi-Stage Forensics Pipeline Architecture

<div align="center">
  <img src="docs/assets/architecture_forensics_pipeline.png" alt="Name That LLM · Multi-Stage Attribution & Spec-Gate Architecture" width="100%"/>
</div>

---

## 3. The Research Story (3 Acts)

### Act I · The `OOF 0.7365 vs. LB 0.508` Wake-Up Call ([`E01`](experiments/E01_overfit_trap_oof_vs_lb.json))
In 18-class LLM authorship forensics (GPT, Claude, Gemini, Qwen, GLM, Kimi), optimizing post-processing on local OOF is notoriously deceptive:
- Our early 5-fold `argmax` model scored **`0.5609` OOF / `0.550` LB** (a healthy `0.011` gap).
- Adding an aggressive SVM + clustering + assignment pipeline inflated OOF by **`+0.176` (`0.7365`)**—yet **crashed Public LB by `−0.042` (`0.508`)**.
- **Engineering Response:** We encoded hard anti-overfitting gates into [`llm_forensics.governance.spec_gate`](llm_forensics/governance/spec_gate.py) and [WORKFLOW.md](WORKFLOW.md): every intervention must be pre-registered with a single variable, noise-floor calibration (`σ ≈ 0.009`), arithmetic `OOF − LB` gap enforcement (`≤ 0.030`), and strict `GroupKFold(prompt_id)` evaluation.

### Act II · Cross-Model Log-Likelihood Forensics (`0.651 → 0.730 → 0.752`) ([`E02`](experiments/E02_multi_reader_0730.json), [`E03`](experiments/E03_multi_backbone_0752_anchor.json))
Grounded in zero-shot & white-box LLM detection literature (**DetectGPT**, ICML 2023; **Fast-DetectGPT**, ICLR 2024; **Binoculars**, ICML 2024), we shifted from surface heuristics to **multi-backbone per-token causal-LM log-likelihood ratios** paired with **Entropic Optimal Transport / Sinkhorn scaling** (Cuturi, NeurIPS 2013) to align marginals with Balanced Accuracy:
- Verified Public LB **`0.730`** (`#59055444`) via multi-backbone log-likelihood readers + damped Sinkhorn calibration (`llm_forensics.calibration.sinkhorn`) + family-preserving typographic/n-gram residual disambiguation (`llm_forensics.readers.stylometry`).
- Upgraded **`0.752`** anchor (`#60050182`, queued): Stage-1 `Qwen3.8-27B NF4` + dedicated **GLM-5.3 INT4**, **Kimi-K3 INT3**, **4-tag GPT Class-LM**, exact injective prompt-group DP, and **ATLAS** paired-prompt Fisher LDA sibling verification (`llm_forensics.calibration.prompt_grouping`).

### Act III · Forensic Error Audit, Honest `E04` Rejection & Zero-GPU `E05` Breakthrough ([`E04`](experiments/E04_gemini4_classlm_qlora.json), [`E05`](experiments/E05_orthogonal_stylometry_27k.json))
Auditing all **2,699 official training rows** on frozen `Qwen3.8-27B` OOF uncovered a crystal-clear structural blind spot: **61.5% of all errors (549/893) are intra-family**, and the **#1 unserved error bucket in the entire competition is Gemini-4** (`97.9%` of Gemini errors — 188/192 — stay inside Gemini; `3.7-flash ↔ 3.8-flash` alone causes **99 errors**):

<div align="center">
  <img src="docs/assets/confusion_family_heatmap.png" alt="18x18 Forensic Confusion Matrix Highlighting Gemini-4" width="88%"/>
</div>

1. **Honest `E04` Negative Result (`REJECTED` by Spec Gate):** Fine-tuning `Qwen3-4B-Base` 4-bit NF4 Class-Tagged QLoRA on 1,390 deduplicated Gemini-4 panels (528 steps, RTX 5070 Ti) achieved only `0.4383` Gemini-4 BA (`-0.0011` marginal 18-class OOF vs. frozen `27B` `0.6691`). Generative cross-entropy diluted ~99.9% of gradients onto generic content tokens → **blocked from submission**.
2. **Fast `E05a` Early Stop:** `ModernBERT-Large` (395M) underfit 2,159 training rows (`val_BA = 0.257`) → early-stopped after Fold 0 Epoch 2 to preserve compute budget.
3. **Accepted `E05` Zero-GPU Orthogonal Breakthrough (`#60063497`, `0.76+` candidate):** Why did `E05` beat both heavy neural fine-tunes? Because **sub-BPE character n-grams (`char_wb 2-5`) + word n-grams (`1-2`) + 22 explicit typography features** (200,022 features trained on `train.csv` `3×` + 27,000 deduplicated `cos < 0.70` external pool rows) capture orthographic and punctuation micro-fingerprints that **BPE neural decoders compress away**:
   - Standalone 5-fold `GroupKFold(prompt_id)` BA jumped `0.32152 → 0.43158` (**`+0.11006`**).
   - Strict nested 5-fold blend over frozen `Qwen3.8-27B`: **`+0.00666`** (**PASSED `>= +0.004` GATE!**).
   - Mass-preserving intra-family residual (`w=0.30`) over multi-reader `27B + S + LL`: **`+0.00592` overall / `+0.01167` Gemini-4** — exported as a version-independent **`14.50 MB` pure-NumPy bundle** (`~2s` CPU, zero GPU VRAM) and submitted cleanly as Kaggle `#60063497`!

---

## 4. Quickstart & Verification

```bash
# Install the lightweight CPU library (numpy, pandas, scipy, scikit-learn)
pip install -e .

# Optional: install GPU QLoRA training extras (torch, transformers, peft, bitsandbytes, safetensors)
pip install -e ".[train]"

# 1. Run all 28 offline unit & contract tests (zero GPU, zero external data required)
python -m unittest discover -s tests -v

# 2. Run the 6-step Spec-Driven Governance Gate across all 5 milestone specs
llm-forensics check-specs

# 3. Run the interactive CPU calibration & forensic feature demo
llm-forensics demo-calibrate
```

<details>
<summary><b>🗂️ Expand Package Layout & Paper-to-Code SOTA Lineage</b></summary>

<br/>

```text
name-that-llm/
├── pyproject.toml                       # Installable `llm-forensics` v1.0.0 (+ optional [train] extras)
├── WORKFLOW.md                          # 6-step Spec-Driven Development (SDD) contract
├── llm_forensics/
│   ├── __init__.py                      # Public API & canonical 18-class LABELS
│   ├── cli.py                           # Unified CLI: check-specs | demo-calibrate | train-gemini4
│   ├── readers/
│   │   ├── class_tagged_lm.py           # 54 tag-diff features, head inference, LoRA merge, QLoRA pipeline
│   │   └── stylometry.py                # Typographic invariants (spaced_punct/curly_quotes/em_dash) + StyleGrams
│   ├── calibration/
│   │   ├── sinkhorn.py                  # Entropic Optimal Transport / damped Sinkhorn-Knopp balancer
│   │   └── prompt_grouping.py           # Exact injective prompt-group DP & paired-prompt Fisher LDA contrast
│   └── governance/
│       └── spec_gate.py                 # 6-step experiment spec validator & anti-overfitting gate
├── experiments/
│   ├── E01_overfit_trap_oof_vs_lb.json  # REJECTED · OOF 0.7365 vs LB 0.508 negative-result record
│   ├── E02_multi_reader_0730.json       # ACCEPTED · Verified Public LB 0.730 (#59055444)
│   ├── E03_multi_backbone_0752_anchor.json # ACCEPTED · Stage-1 27B + family stack (#60050182 queued)
│   ├── E04_gemini4_classlm_qlora.json   # REJECTED · Honest negative result (-0.0011 OOF) -> blocked!
│   └── E05_orthogonal_stylometry_27k.json # ACCEPTED · +0.0067 nested CV / +0.0117 Gemini-4 -> Kaggle #60063497
├── docs/
│   ├── COMPETITION_THINKING.md          # Competition Thinking & Personal ML Decision-Making Playbook
│   └── assets/                          # Nano Banana architecture diagram, LB story & confusion heatmap
└── tests/                               # Fast, offline, zero-GPU unit & contract test suite (28 tests)
```

| Paper / Venue | Core Concept | Module in `llm_forensics` |
|---|---|---|
| **DetectGPT / Fast-DetectGPT** (ICML 2023 / ICLR 2024) | Conditional token log-probability scoring | [`readers/class_tagged_lm.py`](llm_forensics/readers/class_tagged_lm.py) |
| **Binoculars** (Hans et al., ICML 2024) | Cross-perplexity ratio across observer/performer LMs | [`readers/class_tagged_lm.py`](llm_forensics/readers/class_tagged_lm.py) (`extract_tag_diff_features`) |
| **LoRA / QLoRA** (ICLR 2022 / NeurIPS 2023) | Low-rank 4-bit parameter-efficient adaptation & FP16 merge | [`readers/class_tagged_lm.py`](llm_forensics/readers/class_tagged_lm.py) (`merge_lora_weights`, `TrainConfig`) |
| **Sinkhorn Distances** (Cuturi, NeurIPS 2013) | Entropic Optimal Transport matrix scaling | [`calibration/sinkhorn.py`](llm_forensics/calibration/sinkhorn.py) (`sinkhorn_balance`) |

</details>
