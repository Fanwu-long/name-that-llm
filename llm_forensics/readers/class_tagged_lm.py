"""Class-Tagged Discriminative Language Model reader & QLoRA training pipeline.

Core idea (grounded in cross-model likelihood ratio forensics):
- Prepend each candidate class tag `"Model: <class>\\n"` to a passage and compute
  exact per-token conditional log-probabilities `lp` of shape `(K, T)`.
- Subtract the per-token cross-tag mean `D = lp - lp.mean(0, keepdims=True)` so
  shared topical perplexity cancels out, yielding 54 length-invariant tag-difference
  features for 4-way family readers (such as Gemini-4 or GPT-4).
- All heavy GPU dependencies (`torch`, `transformers`, `peft`, `bitsandbytes`,
  `safetensors`) are lazily imported so CPU inference and unit tests run with zero GPU.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

GEMINI4_AUTHORS: tuple[str, ...] = (
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
)


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters and paths for leak-free Class-Tagged QLoRA training."""

    base_model: Path = Path(r"D:\models\Qwen3-4B-Base")
    pool_path: Path = Path(r"D:\ntl_work\data\nlm_pool_v5.parquet")
    train_csv: Path = Path(r"D:\ntl_data\train.csv")
    oof_27b_path: Path = Path(r"D:\ntl_data\oof__q38r4__oof.npz")
    out_dir: Path = Path(r"D:\ntl_work\gemini4_clm_out")
    authors: tuple[str, ...] = GEMINI4_AUTHORS
    max_len: int = 320
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    batch_size: int = 2
    grad_accum: int = 16
    epochs: int = 2
    lr: float = 1.5e-4
    seed: int = 42
    dedup_cosine_threshold: float = 0.70
    min_chars: int = 40

    @property
    def lora_scale(self) -> float:
        return float(self.lora_alpha) / float(self.lora_r)

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for key in ("base_model", "pool_path", "train_csv", "oof_27b_path", "out_dir"):
            raw[key] = str(raw[key])
        raw["authors"] = list(self.authors)
        raw["lora_scale"] = self.lora_scale
        return raw


def extract_tag_diff_features(lp: np.ndarray) -> np.ndarray:
    """Compute exact tag-difference per-token log-probability features.

    For a 4-class family reader (`lp.shape == (4, T)`), returns the exact 54-dim vector:
      - 4 classes * 12 statistics = 48 features:
        mean, std, percentiles [10, 25, 50, 75, 90],
        early-window means [:16], [:32], [:64], second-half mean [T//2:],
        and fraction of tokens where class `c` achieves the highest log-prob.
      - C(4, 2) = 6 pairwise t-like contrast statistics:
        mean(lp[a] - lp[b]) / (std(lp[a] - lp[b]) / sqrt(T) + 1e-6).

    Invariance property: adding any per-token baseline offset `b[t]` to all K rows
    leaves every single feature mathematically unchanged.
    """
    arr = np.asarray(lp, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array of shape (K, T), got shape {arr.shape}")
    k, t = arr.shape
    if k < 2 or t < 2:
        raise ValueError(f"Expected at least 2 classes and 2 tokens, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Per-token log-probabilities must be finite")

    centered = arr - arr.mean(axis=0, keepdims=True)
    best = centered.argmax(axis=0)
    feats: list[float] = []

    for c in range(k):
        d = centered[c]
        q10, q25, q50, q75, q90 = np.percentile(d, [10, 25, 50, 75, 90])
        feats.extend(
            [
                float(d.mean()),
                float(d.std()),
                float(q10),
                float(q25),
                float(q50),
                float(q75),
                float(q90),
                float(d[:16].mean()),
                float(d[:32].mean()),
                float(d[:64].mean()),
                float(d[t // 2 :].mean()),
                float((best == c).mean()),
            ]
        )

    sqrt_t = math.sqrt(float(t))
    for a_idx, b_idx in itertools.combinations(range(k), 2):
        diff = arr[a_idx] - arr[b_idx]
        feats.append(float(diff.mean() / (diff.std() / sqrt_t + 1e-6)))

    return np.asarray(feats, dtype=np.float64)


def head_predict_proba(X: np.ndarray, head_dict: Mapping[str, Any]) -> np.ndarray:
    """Predict calibrated class probabilities from an exported linear head JSON dict.

    Pure NumPy inference matching `StandardScaler + LogisticRegression.predict_proba`.
    Accepts either a single sample `(F,)` or a batch `(N, F)` and always returns `(N, K)`.
    """
    required = ("mean", "scale", "coef", "intercept")
    missing = [k for k in required if k not in head_dict]
    if missing:
        raise ValueError(f"head_dict missing required keys: {missing}")

    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D feature array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("Feature matrix contains non-finite values")

    mean = np.asarray(head_dict["mean"], dtype=np.float64)
    scale = np.asarray(head_dict["scale"], dtype=np.float64)
    coef = np.asarray(head_dict["coef"], dtype=np.float64)
    intercept = np.asarray(head_dict["intercept"], dtype=np.float64)

    if mean.ndim != 1 or scale.ndim != 1 or mean.shape != scale.shape:
        raise ValueError("head_dict mean and scale must be matching 1D vectors")
    if arr.shape[1] != mean.shape[0]:
        raise ValueError(f"Feature dimension mismatch: got {arr.shape[1]}, expected {mean.shape[0]}")
    if coef.ndim != 2 or coef.shape[1] != mean.shape[0]:
        raise ValueError(f"Invalid coef shape {coef.shape} for {mean.shape[0]} features")
    if np.any(scale <= 0.0) or not (
        np.isfinite(mean).all()
        and np.isfinite(scale).all()
        and np.isfinite(coef).all()
        and np.isfinite(intercept).all()
    ):
        raise ValueError("head_dict parameters must be finite with strictly positive scale")

    z = (arr - mean[None, :]) / scale[None, :]
    logits = z @ coef.T + intercept[None, :]

    # Binary LogisticRegression exports shape (1, F) coef -> 2-class probabilities
    if logits.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-np.clip(logits[:, 0], -500.0, 500.0)))
        return np.stack([1.0 - p1, p1], axis=1)

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    return exp_l / exp_l.sum(axis=1, keepdims=True)


def merge_lora_weights(
    model: Any,
    adapter: Path | str | Mapping[str, Any],
    scale: float,
) -> int:
    """Merge standalone LoRA A/B weights directly into linear layers (`W += scale * B @ A`).

    Supports both:
    - Real `torch.nn.Module` + `.safetensors` path (FP32 accumulation matching Kaggle T4 inference).
    - In-memory state dict + lightweight/mock modules with `named_modules()` (for CPU unit tests).

    Returns the number of merged projection layers.
    """
    if not math.isfinite(scale):
        raise ValueError(f"LoRA merge scale must be finite, got {scale}")

    if isinstance(adapter, (str, Path)):
        from safetensors.torch import load_file

        sd = load_file(str(adapter))
    elif isinstance(adapter, Mapping):
        sd = dict(adapter)
    else:
        raise TypeError("adapter must be a safetensors Path/str or a state-dict Mapping")

    if not sd:
        raise ValueError("Adapter state dict is empty")

    mods = dict(model.named_modules())
    layer_names = sorted({k.rsplit(".", 1)[0] for k in sd if k.endswith((".lora_A", ".lora_B"))})
    if not layer_names:
        raise ValueError("No '*.lora_A' / '*.lora_B' keys found in adapter")

    # Detect whether weights are PyTorch tensors without requiring torch at import time.
    first_weight = mods[layer_names[0]].weight if layer_names[0] in mods else None
    is_torch = first_weight is not None and type(first_weight).__module__.startswith("torch")

    if is_torch:
        import torch

        with torch.no_grad():
            for name in layer_names:
                if name not in mods:
                    raise KeyError(f"Target module '{name}' not found in model")
                a_key, b_key = f"{name}.lora_A", f"{name}.lora_B"
                if a_key not in sd or b_key not in sd:
                    raise KeyError(f"Incomplete LoRA pair for module '{name}'")
                lin = mods[name]
                dev = lin.weight.device
                mat_a = sd[a_key].to(dev, torch.float32)
                mat_b = sd[b_key].to(dev, torch.float32)
                w = lin.weight.data.float()
                w.add_(mat_b @ mat_a, alpha=float(scale))
                lin.weight.data.copy_(w.to(lin.weight.dtype))
                del w
    else:
        for name in layer_names:
            if name not in mods:
                raise KeyError(f"Target module '{name}' not found in model")
            a_key, b_key = f"{name}.lora_A", f"{name}.lora_B"
            if a_key not in sd or b_key not in sd:
                raise KeyError(f"Incomplete LoRA pair for module '{name}'")
            lin = mods[name]
            mat_a = np.asarray(sd[a_key], dtype=np.float64)
            mat_b = np.asarray(sd[b_key], dtype=np.float64)
            orig_dtype = np.asarray(lin.weight).dtype
            merged = np.asarray(lin.weight, dtype=np.float64) + float(scale) * (mat_b @ mat_a)
            lin.weight = merged.astype(orig_dtype)

    return len(layer_names)


def deduplicate_external_panels(
    pool_df: pd.DataFrame,
    train_texts: Sequence[str],
    authors: Sequence[str] = GEMINI4_AUTHORS,
    cosine_threshold: float = 0.70,
    min_chars: int = 40,
    seed: int = 42,
    extra_pair: tuple[str, str] | None = ("gemini-3.7-flash", "gemini-3.8-flash"),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Build strictly prompt-matched external panels with zero leakage to official `train.csv`.

    Removes exact string duplicates and drops any entire `(src, prompt_key)` group whose
    maximum TF-IDF word (1, 2)-gram cosine similarity to official `train_texts` meets or
    exceeds `cosine_threshold`.
    """
    required_cols = {"src", "prompt_key", "model", "text"}
    missing = required_cols - set(pool_df.columns)
    if missing:
        raise ValueError(f"pool_df missing required columns: {sorted(missing)}")

    sub = pool_df[pool_df["model"].isin(authors)].copy()
    sub["text"] = sub["text"].fillna("").astype(str).str.strip()
    sub = sub[sub["text"].str.len() >= min_chars].drop_duplicates(
        subset=["src", "prompt_key", "model"]
    )

    clean_train = [str(t).strip() for t in train_texts if str(t).strip()]
    train_set = set(clean_train)
    sub = sub[~sub["text"].isin(train_set)].reset_index(drop=True)

    leaked_groups: set[tuple[Any, Any]] = set()
    if len(sub) > 0 and len(clean_train) > 0:
        vec = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), sublinear_tf=True)
        x_tr = vec.fit_transform(clean_train)
        x_pool = vec.transform(sub["text"].tolist())
        max_sim = np.zeros(len(sub), dtype=np.float32)
        chunk = 4096
        x_tr_t = x_tr.T.tocsr()
        for i in range(0, len(sub), chunk):
            sims = (x_pool[i : i + chunk] @ x_tr_t).max(axis=1).toarray().ravel()
            max_sim[i : i + chunk] = sims
        leaked_mask = max_sim >= cosine_threshold
        leaked_groups = set(
            zip(
                sub.loc[leaked_mask, "src"].tolist(),
                sub.loc[leaked_mask, "prompt_key"].tolist(),
            )
        )
        if leaked_groups:
            keep = [
                (s, p) not in leaked_groups
                for s, p in zip(sub["src"].tolist(), sub["prompt_key"].tolist())
            ]
            sub = sub[keep].reset_index(drop=True)

    n_authors = len(authors)
    counts = sub.groupby(["src", "prompt_key"])["model"].nunique()
    complete_keys = set(counts[counts == n_authors].index.tolist())
    mask_complete = [
        (s, p) in complete_keys for s, p in zip(sub["src"].tolist(), sub["prompt_key"].tolist())
    ]
    df_complete = sub[mask_complete].copy()

    parts = [df_complete]
    n_extra_pairs = 0
    if extra_pair is not None and len(extra_pair) == 2:
        rem = sub[~np.asarray(mask_complete, dtype=bool) & sub["model"].isin(extra_pair)].copy()
        if len(rem) > 0:
            c2 = rem.groupby(["src", "prompt_key"])["model"].nunique()
            p2_keys = set(c2[c2 == 2].index.tolist())
            n_extra_pairs = len(p2_keys)
            m2 = [(s, p) in p2_keys for s, p in zip(rem["src"].tolist(), rem["prompt_key"].tolist())]
            parts.append(rem[m2].copy())

    combined = pd.concat(parts, ignore_index=True) if parts else sub.iloc[:0].copy()
    rng = np.random.default_rng(seed)
    keys_sorted = sorted(complete_keys)
    rng.shuffle(keys_sorted)
    n_val = min(len(keys_sorted) // 2, max(1, len(keys_sorted) // 20)) if len(keys_sorted) >= 2 else 0
    val_keys = set(keys_sorted[:n_val])
    is_val = [(s, p) in val_keys for s, p in zip(combined["src"].tolist(), combined["prompt_key"].tolist())]
    val_df = combined[is_val].reset_index(drop=True)
    tr_df = combined[~np.asarray(is_val, dtype=bool)].reset_index(drop=True)

    stats = {
        "dropped_leaked_groups": len(leaked_groups),
        "complete_panels": len(complete_keys),
        "extra_pairs": n_extra_pairs,
        "train_rows": len(tr_df),
        "val_rows": len(val_df),
    }
    return tr_df, val_df, stats


def train_gemini4_pipeline(cfg: TrainConfig) -> dict[str, Any]:
    """Execute the full leak-free Qwen3-4B-Base Gemini-4 Class-Tagged QLoRA pipeline.

    Requires optional `[train]` extras (`torch`, `transformers`, `peft`, `bitsandbytes`,
    `safetensors`) and a CUDA GPU.
    """
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader, Dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        get_cosine_schedule_with_warmup,
    )

    t0 = time.time()

    def _log(*args: Any) -> None:
        print(f"[gem4 {time.time() - t0:7.1f}s]", *args, flush=True)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_csv(cfg.train_csv)
    pool_df = pd.read_parquet(cfg.pool_path)
    tr_df, _, ds_stats = deduplicate_external_panels(
        pool_df,
        train_df["text"].fillna("").astype(str).tolist(),
        authors=cfg.authors,
        cosine_threshold=cfg.dedup_cosine_threshold,
        min_chars=cfg.min_chars,
        seed=cfg.seed,
    )
    _log("Deduplicated matched dataset:", ds_stats)

    tokenizer = AutoTokenizer.from_pretrained(str(cfg.base_model), local_files_only=True)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos = tokenizer.eos_token_id

    class _TaggedDataset(Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.samples: list[tuple[list[int], int]] = []
            for text, model_name in zip(frame["text"].tolist(), frame["model"].tolist()):
                p_ids = tokenizer.encode(f"Model: {model_name}\n", add_special_tokens=False)
                t_ids = tokenizer.encode(text, add_special_tokens=False)[: cfg.max_len - len(p_ids) - 1]
                if len(t_ids) < 12:
                    continue
                ids = p_ids + t_ids + ([eos] if eos is not None else [])
                self.samples.append((ids, len(p_ids)))

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int) -> tuple[list[int], int]:
            return self.samples[idx]

    def _collate(batch: list[tuple[list[int], int]]) -> dict[str, Any]:
        max_l = ((max(len(ids) for ids, _ in batch) + 7) // 8) * 8
        bs = len(batch)
        input_ids = torch.full((bs, max_l), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_l), dtype=torch.long)
        labels = torch.full((bs, max_l), -100, dtype=torch.long)
        for i, (ids, plen) in enumerate(batch):
            length = len(ids)
            input_ids[i, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :length] = 1
            labels[i, plen:length] = torch.tensor(ids[plen:], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    ds = _TaggedDataset(tr_df)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=_collate)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        str(cfg.base_model),
        quantization_config=bnb,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    total_opt_steps = math.ceil(len(loader) / cfg.grad_accum) * cfg.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(10, int(0.05 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, cfg.epochs + 1):
        for step, batch in enumerate(loader, 1):
            batch = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss / cfg.grad_accum
            loss.backward()
            if step % cfg.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

    adapter_path = cfg.out_dir / "ntl_classlm_gemini4_adapter.safetensors"
    sd = {}
    for name, module in model.base_model.model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "lora_B") and "default" in module.lora_A:
            sd[f"{name}.lora_A"] = module.lora_A["default"].weight.detach().to(torch.float16).cpu().contiguous()
            sd[f"{name}.lora_B"] = module.lora_B["default"].weight.detach().to(torch.float16).cpu().contiguous()
    save_file(sd, str(adapter_path))
    _log(f"Exported clean LoRA adapter ({len(sd) // 2} projections) -> {adapter_path}")

    del model, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()

    # Exact FP16 merged inference & 5-fold GroupKFold calibration
    fp16_model = AutoModelForCausalLM.from_pretrained(
        str(cfg.base_model),
        dtype=torch.float16,
        attn_implementation="sdpa",
        local_files_only=True,
        device_map={"": 0},
    )
    fp16_model.eval()
    fp16_model.config.use_cache = False
    merge_lora_weights(fp16_model, adapter_path, cfg.lora_scale)

    authors_list = list(cfg.authors)
    gem_df = train_df[train_df["model"].isin(authors_list)].reset_index(drop=True)
    prefixes = [tokenizer.encode(f"Model: {g}\n", add_special_tokens=False) for g in authors_list]
    texts = gem_df["text"].fillna("").astype(str).tolist()
    k_cls = len(authors_list)
    n_feats = 12 * k_cls + (k_cls * (k_cls - 1)) // 2
    x_mat = np.zeros((len(texts), n_feats), dtype=np.float64)
    wt = fp16_model.lm_head.weight

    for i in range(0, len(texts), 8):
        chunk_texts = texts[i : i + 8]
        items: list[tuple[list[int], int]] = []
        tok_lens: list[int] = []
        for txt in chunk_texts:
            t_ids = tokenizer.encode(txt, add_special_tokens=False)[: cfg.max_len - 16]
            if eos is not None:
                t_ids = t_ids + [eos]
            tok_lens.append(len(t_ids))
            for p_ids in prefixes:
                items.append((p_ids + t_ids, len(p_ids)))
        max_l = max(len(ids) for ids, _ in items)
        x_tok = torch.full((len(items), max_l), pad_id, dtype=torch.long)
        att = torch.zeros((len(items), max_l), dtype=torch.long)
        lab = torch.full((len(items), max_l), -100, dtype=torch.long)
        for r, (ids, h) in enumerate(items):
            x_tok[r, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            att[r, : len(ids)] = 1
            lab[r, h : len(ids)] = torch.tensor(ids[h:], dtype=torch.long)
        x_tok, att, lab = x_tok.to("cuda"), att.to("cuda"), lab.to("cuda")
        with torch.inference_mode():
            h_out = fp16_model.model(input_ids=x_tok, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            mask = tgt != -100
            rows_idx = mask.nonzero(as_tuple=False)[:, 0]
            hs, tg = h_out[mask], tgt[mask]
            parts = []
            for a in range(0, len(tg), 512):
                logits_c = (hs[a : a + 512] @ wt.t()).float()
                parts.append(torch.log_softmax(logits_c, dim=-1).gather(1, tg[a : a + 512, None]).squeeze(1))
            all_lp = torch.cat(parts, dim=0).cpu().numpy()
            rows_np = rows_idx.cpu().numpy()
        for b_idx, t_len in enumerate(tok_lens):
            lp_k = np.zeros((k_cls, t_len), dtype=np.float32)
            for c in range(k_cls):
                vals = all_lp[rows_np == (b_idx * k_cls + c)]
                lp_k[c, : len(vals)] = vals
            x_mat[i + b_idx] = extract_tag_diff_features(lp_k)

    y = np.asarray([authors_list.index(m) for m in gem_df["model"].tolist()], dtype=np.int64)
    groups = gem_df["prompt_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)
    best_c, best_ba = 0.1, -1.0
    for c_val in (0.01, 0.03, 0.1, 0.3, 1.0):
        oof_p = np.zeros((len(gem_df), k_cls), dtype=np.float64)
        for tr_i, va_i in gkf.split(x_mat, y, groups):
            sc = StandardScaler().fit(x_mat[tr_i])
            clf = LogisticRegression(C=c_val, max_iter=2000).fit(sc.transform(x_mat[tr_i]), y[tr_i])
            oof_p[va_i] = clf.predict_proba(sc.transform(x_mat[va_i]))
        ba = float(balanced_accuracy_score(y, oof_p.argmax(1)))
        if ba > best_ba:
            best_c, best_ba = c_val, ba

    sc_final = StandardScaler().fit(x_mat)
    clf_final = LogisticRegression(C=best_c, max_iter=2000).fit(sc_final.transform(x_mat), y)
    head = {
        "authors": authors_list,
        "lora_r": cfg.lora_r,
        "lora_alpha": cfg.lora_alpha,
        "lora_scale": cfg.lora_scale,
        "max_len": cfg.max_len,
        "C": best_c,
        "cv5_gemini4_ba": round(best_ba, 5),
        "adapter_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        "mean": sc_final.mean_.tolist(),
        "scale": sc_final.scale_.tolist(),
        "coef": clf_final.coef_.tolist(),
        "intercept": clf_final.intercept_.tolist(),
    }
    head_path = cfg.out_dir / "ntl_classlm_gemini4_head.json"
    head_path.write_text(json.dumps(head, indent=2), encoding="utf-8")
    _log(f"Finished training & calibration: 5-fold BA={best_ba:.4f}, head -> {head_path}")
    return {"adapter_path": str(adapter_path), "head_path": str(head_path), "cv5_ba": best_ba, "dataset": ds_stats}
