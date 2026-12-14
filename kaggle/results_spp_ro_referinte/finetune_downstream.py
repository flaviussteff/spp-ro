#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Downstream fine-tuning of the SPP-Ro models and of reference models on Romanian tasks.

Question: does SPP change what the model is good for after pretraining (better, worse, or the same)? Every model gets the
same recipe on the same data and the per-example test predictions are saved, so the models are compared on the same
examples (paired tests, Holm), as in evals/. Two Holm families: the SPP comparisons (our models against each other: does
SPP change downstream?) and the reference comparisons (other models against Base-Ro: where do our models stand?), so the
SPP p-values do not depend on how many reference models are added.

Tasks (parquet mirrors on the Hugging Face Hub, read without the `datasets` library):
  laroseda  product-review sentiment (LaRoSeDa: mteb/romanian_reviews_sentiment), 1-2 stars = negative, 4-5 = positive
  offense   offensive language, 4 classes (RO-Offense: readerbench/ro-offense): OTHER / PROFANITY / INSULT / ABUSE
  moroco    news topic, 6 classes (MOROCO: mteb/Moroco)
  rosts     semantic similarity of sentence pairs, regression (RO-STS: OpenLLM-Ro/ro_sts)

Recipe (fixed before seeing any result, the same for every model of a family): AdamW, linear warm-up 6% then linear
decay, weight decay 0.01, batch 32, 3 epochs, gradient clipping 1.0; learning rate 5e-5 for the decoders, 3e-5 for the
BERT-type encoders (a model too large for batch 32 on a T4 accumulates gradients over micro-batches, MICRO_BS: same batch
of 32 and same update); the epoch is chosen on the dev split (macro-F1, Pearson for RO-STS) and its test predictions are kept.
Decoders: classification head on the last token; our models see the text without BOS and with </s> at the end, as in
pretraining (documents ended by </s>). Precision: bf16 where the GPU has it (RTX 30xx), fp16 + loss scaling on a T4, a
run that goes non-finite in fp16 is redone in fp32.

  python finetune_downstream.py --models Base-Ro,SPP-Ro --tasks laroseda,offense,moroco,rosts --seeds 0,1,2 --out results
  python finetune_downstream.py --tfidf --tasks laroseda,offense,moroco,rosts --out results        # CPU baseline
  python finetune_downstream.py --aggregate results                                              # tables + paired tests
  python finetune_downstream.py --models Base-Ro --model-src Base-Ro=../models/base_ro ...       # a local folder
"""
import os
import sys
import json
import math
import time
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "Base-Ro": "flaviussteff/spp-ro-base",
    "SPP-Ro": "flaviussteff/spp-ro",
    "Filtered-Ro": "flaviussteff/spp-ro-filtered",
    "Base-Ro-rewarm": "flaviussteff/spp-ro-base-rewarm",
    "SPP-Ro-MT": "flaviussteff/spp-ro-mt",
    "SPP-Ro-30": "flaviussteff/spp-ro-dose30",          # after the dose experiment is uploaded
    "SPP-Ro-50": "flaviussteff/spp-ro-dose50",
    "BERT-Ro": "dumitrescustefan/bert-base-romanian-cased-v1",   # 124M, the base of the SPP-Ro safety classifier
    "RoBERT-small": "readerbench/RoBERT-small",
    "RoBERT-base": "readerbench/RoBERT-base",
    "RoBERT-large": "readerbench/RoBERT-large",
    "Qwen2.5-0.5B": "Qwen/Qwen2.5-0.5B",                 # 494M multilingual decoder, not gated
    "Gemma-3-270M": "google/gemma-3-270m",               # gated: accept the licence on the Hub, set HF_TOKEN
}
MICRO_BS = {"Qwen2.5-0.5B": 4}   # gradient accumulation (batch 32 = 8 x 4) where batch 32 does not fit in a 16 GB T4 (peak 10.3 GiB)
OURS = {"Base-Ro", "SPP-Ro", "Filtered-Ro", "Base-Ro-rewarm", "SPP-Ro-MT", "SPP-Ro-30", "SPP-Ro-50"}
REFERENCE = {"SPP-Ro-MT": "Base-Ro-rewarm"}             # paired reference of each model (default Base-Ro), as in evals/
EXTRA_PAIRS = [("SPP-Ro-30", "SPP-Ro"), ("SPP-Ro-50", "SPP-Ro")]   # dose experiment: also against the 10% model
TASKS = {
    "laroseda": dict(repo="mteb/romanian_reviews_sentiment", kind="cls", labels=["negativ", "pozitiv"], max_len=256),
    "offense": dict(repo="readerbench/ro-offense", kind="cls", labels=["OTHER", "PROFANITY", "INSULT", "ABUSE"], max_len=192),
    "moroco": dict(repo="mteb/Moroco", kind="cls", labels=["culture", "finance", "politics", "science", "sports", "tech"], max_len=256),
    "rosts": dict(repo="OpenLLM-Ro/ro_sts", kind="reg", labels=None, max_len=128),
}
DEV_SEED = 12345            # the dev split carved from train is the same for every model and seed


# ----------------------------------------------------------------------------------------------------------- data
def read_split(repo: str, split: str):
    from huggingface_hub import HfApi, hf_hub_download
    rev = "refs/convert/parquet"
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev)
                   if f.startswith(f"default/{split}/") and f.endswith(".parquet"))
    if not files:
        return None
    return pd.concat([pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset", revision=rev)) for f in files], ignore_index=True)


def to_frame(name: str, df: pd.DataFrame) -> pd.DataFrame:
    if name == "laroseda":
        df = df[df["label"].astype(int) != 3]
        title = df["title"].fillna("").astype(str).str.strip()
        text = df["text"].fillna("").astype(str).str.strip()
        return pd.DataFrame({"a": np.where(title != "", title + ". " + text, text), "y": (df["label"].astype(int) >= 4).astype(int)})
    if name == "offense":
        return pd.DataFrame({"a": df["text"].astype(str), "y": df["label"].map(TASKS["offense"]["labels"].index).astype(int)})
    if name == "moroco":
        return pd.DataFrame({"a": df["text"].astype(str), "y": df["label"].astype(int)})
    if name == "rosts":
        return pd.DataFrame({"a": df["sentence1"].astype(str), "b": df["sentence2"].astype(str), "y": df["score"].astype(float)})
    raise KeyError(name)


def load_task(name: str) -> dict:
    t = TASKS[name]
    tr, te, va = (read_split(t["repo"], s) for s in ("train", "test", "validation"))
    tr, te = to_frame(name, tr).reset_index(drop=True), to_frame(name, te).reset_index(drop=True)
    if va is not None:
        va = to_frame(name, va).reset_index(drop=True)
    else:
        from sklearn.model_selection import train_test_split
        tr, va = train_test_split(tr, test_size=0.1, random_state=DEV_SEED, stratify=tr["y"] if t["kind"] == "cls" else None)
        tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
    return {"train": tr, "dev": va, "test": te}


# ----------------------------------------------------------------------------------------------------------- metrics
def metrics(kind: str, y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    if kind == "cls":
        from sklearn.metrics import f1_score
        return {"accuracy": float((y == p).mean()), "macro_f1": float(f1_score(y, p, average="macro"))}
    from scipy.stats import spearmanr
    return {"pearson": float(np.corrcoef(y, p)[0, 1]), "spearman": float(spearmanr(y, p).correlation)}


def main_metric(kind: str) -> str:
    return "macro_f1" if kind == "cls" else "pearson"


# ----------------------------------------------------------------------------------------------------------- fine-tuning
def encode(tok, ours: bool, decoder: bool, a, b, max_len: int):
    if not decoder:
        enc = tok(list(a), list(b) if b is not None else None, truncation=True, max_length=max_len)
        return enc["input_ids"]
    eos = tok.eos_token_id
    texts = list(a) if b is None else [f"{x}\n{z}" for x, z in zip(a, b)]
    ids = tok(texts, add_special_tokens=not ours)["input_ids"]       # ours: no BOS, as in pretraining
    return [x[: max_len - 1] + [eos] for x in ids]


def batches(n: int, bs: int, rng=None):
    idx = np.arange(n) if rng is None else rng.permutation(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def grouped_batches(lengths, bs: int, rng, mega: int = 50):
    """Training batches of similar length (less padding): random order, sorted by length inside blocks of
    `mega` batches, then the batches themselves shuffled. Same examples per epoch as plain shuffling."""
    idx = rng.permutation(len(lengths))
    out = []
    for i in range(0, len(idx), bs * mega):
        block = idx[i:i + bs * mega]
        block = block[np.argsort([lengths[j] for j in block], kind="stable")]
        out += [block[k:k + bs] for k in range(0, len(block), bs)]
    return [out[k] for k in rng.permutation(len(out))]


def collate(seqs, pad_id, torch, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


class NonFinite(RuntimeError):
    pass


def finetune(model_key: str, src: str, task: str, data: dict, seed: int, args, precision: str) -> dict:
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    t = TASKS[task]
    kind, max_len = t["kind"], args.max_len or t["max_len"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = AutoConfig.from_pretrained(src)
    decoder = any(a.endswith("ForCausalLM") for a in (cfg.architectures or []))
    ours = model_key in OURS
    tok = AutoTokenizer.from_pretrained(src)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n_labels = len(t["labels"]) if kind == "cls" else 1
    model = AutoModelForSequenceClassification.from_pretrained(src, num_labels=n_labels, problem_type=("single_label_classification" if kind == "cls" else "regression"))
    model.config.pad_token_id = tok.pad_token_id
    model = model.float().to(device)
    lr = args.lr or (args.lr_decoder if decoder else args.lr_encoder)

    tr, dv, te = data["train"], data["dev"], data["test"]
    if args.limit_train:
        tr = tr.sample(n=min(args.limit_train, len(tr)), random_state=seed).reset_index(drop=True)
    X = {k: encode(tok, ours, decoder, d["a"], d["b"] if "b" in d else None, max_len) for k, d in (("train", tr), ("dev", dv), ("test", te))}
    Y = {k: d["y"].to_numpy() for k, d in (("train", tr), ("dev", dv), ("test", te))}

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    steps = args.epochs * math.ceil(len(X["train"]) / args.bs)
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)) if s >= warm else (s + 1) / warm)
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)
    use_amp = device == "cuda" and amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    pad_id = tok.pad_token_id

    @torch.no_grad()
    def predict(split: str):
        model.eval()
        seqs = X[split]
        order = np.argsort([len(s) for s in seqs])                   # length-sorted batches: less padding
        out = np.zeros(len(seqs), dtype=np.float64 if kind == "reg" else np.int64)
        for b in batches(len(seqs), args.eval_bs):
            ids_b = order[b]
            ids, att = collate([seqs[i] for i in ids_b], pad_id, torch, device)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=att).logits.float()
            out[ids_b] = logits.argmax(-1).cpu().numpy() if kind == "cls" else logits.squeeze(-1).cpu().numpy()
        model.train()
        return out

    rng = np.random.default_rng(seed)
    hist, best = [], None
    bad, t0 = 0, time.time()
    lengths = [len(s) for s in X["train"]]
    model.train()
    micro = args.micro_bs or MICRO_BS.get(model_key, 0)
    for ep in range(args.epochs):
        for b in grouped_batches(lengths, args.bs, rng):
            finite = True
            for c in ([b] if not micro else [b[k:k + micro] for k in range(0, len(b), micro)]):
                ids, att = collate([X["train"][i] for i in c], pad_id, torch, device)
                yb = torch.tensor(Y["train"][c], dtype=torch.long if kind == "cls" else torch.float32, device=device)
                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    loss = model(input_ids=ids, attention_mask=att, labels=yb).loss
                if len(c) != len(b):
                    loss = loss * (len(c) / len(b))           # mean over the whole batch, as without micro-batches
                if not torch.isfinite(loss):
                    finite = False
                    break
                scaler.scale(loss).backward()
            if not finite:
                bad += 1
                opt.zero_grad(set_to_none=True)
                if bad > 20:
                    raise NonFinite(f"pierdere ne-finită de {bad} ori în {precision}")
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        pd_, pt = predict("dev"), predict("test")
        md, mt = metrics(kind, Y["dev"], pd_), metrics(kind, Y["test"], pt)
        hist.append({"epoch": ep + 1, "dev": md, "test": mt})
        score = md[main_metric(kind)]
        score = score if np.isfinite(score) else -np.inf          # constant predictions give a NaN Pearson
        if best is None or score > best["score"]:
            best = {"epoch": ep + 1, "dev": md, "test": mt, "pred": pt.tolist(), "score": score}
        print(f"  [{model_key} | {task} | seed {seed}] epoca {ep + 1}: dev {md} | test {mt} | {time.time() - t0:.0f} s", flush=True)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"model": model_key, "src": src, "task": task, "seed": seed, "kind": kind, "decoder": decoder, "lr": lr, "epochs": args.epochs,
            "bs": args.bs, "micro_bs": micro, "max_len": max_len, "precision": precision if use_amp else "fp32", "n_train": len(X["train"]), "nonfinite_steps": bad,
            "best_epoch": best["epoch"], "dev": best["dev"], "test": best["test"], "history": hist,
            "test_pred": best["pred"], "test_gold": Y["test"].tolist(), "seconds": round(time.time() - t0, 1)}


def run_tfidf(task: str, data: dict) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_union
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    kind = TASKS[task]["kind"]
    vec = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
                     TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300_000))
    tr, dv, te = data["train"], data["dev"], data["test"]
    if kind == "cls":
        Xtr = vec.fit_transform(tr["a"])
        Xdv, Xte = vec.transform(dv["a"]), vec.transform(te["a"])
        best = None
        for C in (0.5, 2.0, 8.0, 32.0):
            clf = LogisticRegression(C=C, max_iter=3000).fit(Xtr, tr["y"])
            md = metrics(kind, dv["y"], clf.predict(Xdv))
            if best is None or md["macro_f1"] > best[1]["macro_f1"]:
                best = (C, md, clf)
        C, md, clf = best
        pt = clf.predict(Xte)
        extra = {"C": C}
    else:                                   # cosine similarity of the TF-IDF vectors (no training): the classic STS baseline
        vec.fit(pd.concat([tr["a"], tr["b"]]))

        def cos(d):
            A, B = vec.transform(d["a"]), vec.transform(d["b"])
            num = np.asarray(A.multiply(B).sum(1)).ravel()
            den = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel() * np.asarray(B.multiply(B).sum(1)).ravel()) + 1e-9
            return num / den
        md, pt, extra = metrics(kind, dv["y"], cos(dv)), cos(te), {}
    return {"model": "TF-IDF", "src": "sklearn", "task": task, "seed": 0, "kind": kind, "decoder": False, **extra,
            "dev": md, "test": metrics(kind, te["y"], pt), "test_pred": np.asarray(pt).tolist(), "test_gold": te["y"].tolist(),
            "seconds": round(time.time() - t0, 1)}


# ----------------------------------------------------------------------------------------------------------- aggregation
def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def paired_test(kind: str, gold, pa, pb, n_perm: int = 10000, seed: int = 0):
    """A vs B on the same test examples; pa / pb = per-example predictions, one row per seed (seeds averaged).
    Classification: per-example accuracy averaged over seeds, exact-style sign-flip permutation test on the differences.
    Regression: Pearson of the seed-averaged predictions, paired bootstrap of the difference."""
    rng = np.random.default_rng(seed)
    gold = np.asarray(gold)
    if kind == "cls":
        ca, cb = (np.asarray(pa) == gold).mean(0), (np.asarray(pb) == gold).mean(0)
        d = ca - cb
        obs = d.mean()
        signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
        null = (signs * d).mean(1)
        p = (np.sum(np.abs(null) >= abs(obs) - 1e-12) + 1) / (n_perm + 1)
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        return float(obs), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], float(p)
    ya, yb = np.asarray(pa).mean(0), np.asarray(pb).mean(0)
    obs = np.corrcoef(gold, ya)[0, 1] - np.corrcoef(gold, yb)[0, 1]
    boot = []
    for _ in range(2000):
        i = rng.integers(0, len(gold), len(gold))
        boot.append(np.corrcoef(gold[i], ya[i])[0, 1] - np.corrcoef(gold[i], yb[i])[0, 1])
    boot = np.asarray(boot)
    p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()) + 1 / len(boot))
    return float(obs), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], float(p)


def aggregate(out_dir: Path):
    runs = [json.load(open(f, encoding="utf-8")) for f in sorted(out_dir.glob("*/*.json"))]
    if not runs:
        raise SystemExit(f"nicio rulare în {out_dir}")
    by = {}
    for r in runs:
        by.setdefault((r["task"], r["model"]), []).append(r)
    lines = ["# Downstream fine-tuning: results", "",
             f"Mean ± standard deviation over seeds (n = seeds); test split; the epoch is chosen on dev. Generated by finetune_downstream.py --aggregate.", ""]
    summary = {"tables": {}, "comparisons": []}
    names = {k[1] for k in by}
    order = [m for m in MODELS if m in names] + sorted(names - set(MODELS) - {"TF-IDF"}) + ["TF-IDF"]
    for task in TASKS:
        kind = TASKS[task]["kind"]
        cols = ["accuracy", "macro_f1"] if kind == "cls" else ["pearson", "spearman"]
        present = [m for m in order if (task, m) in by]
        if not present:
            continue
        lines += [f"## {task}", "", "| model | n | " + " | ".join(cols) + " |", "|---|---:|" + "---:|" * len(cols)]
        summary["tables"][task] = {}
        for m in present:
            rs = by[(task, m)]
            vals = {c: [100 * r["test"][c] for r in rs] for c in cols}
            summary["tables"][task][m] = {c: [float(np.mean(v)), float(np.std(v))] for c, v in vals.items()} | {"n": len(rs)}
            lines.append(f"| {m} | {len(rs)} | " + " | ".join(f"{np.mean(v):.2f} ± {np.std(v):.2f}" for v in vals.values()) + " |")
        lines.append("")
        pairs = [(m, REFERENCE.get(m, "Base-Ro")) for m in present] + EXTRA_PAIRS   # TF-IDF vs Base-Ro too: the weak baseline
        for m, ref in pairs:
            if m == ref or (task, m) not in by or (task, ref) not in by:
                continue
            ra, rb = by[(task, m)], by[(task, ref)]
            gold = ra[0]["test_gold"]
            d, ci, p = paired_test(kind, gold, [r["test_pred"] for r in ra], [r["test_pred"] for r in rb])
            summary["comparisons"].append({"task": task, "a": m, "b": ref, "metric": "accuracy" if kind == "cls" else "pearson",
                                           "delta": d, "ci95": ci, "p": p, "n_seeds": [len(ra), len(rb)]})
    if summary["comparisons"]:
        comps = summary["comparisons"]
        for c in comps:
            c["family"] = "SPP" if c["a"] in OURS else "reference"
        comps.sort(key=lambda c: (c["family"] != "SPP", list(TASKS).index(c["task"])))
        for fam in ("SPP", "reference"):
            idx = [i for i, c in enumerate(comps) if c["family"] == fam]
            for i, a in zip(idx, holm([comps[i]["p"] for i in idx]) if idx else []):
                comps[i]["p_holm"] = float(a)
        lines += ["## Paired comparisons (same test examples)", "",
                  "Δ = A − B: accuracy averaged over seeds per example (classification, sign-flip permutation test) or Pearson of the "
                  "seed-averaged predictions (RO-STS, paired bootstrap). Holm within each family: SPP = our models against each other "
                  "(does SPP change downstream?), reference = other models against Base-Ro (where do our models stand?).", "",
                  "| family | task | A | B | Δ (points) | 95% CI | p | p Holm |", "|---|---|---|---|---:|---|---:|---:|"]
        def fp(p):
            return "<0.001" if p < 0.001 else f"{p:.3f}"
        for c in summary["comparisons"]:
            sig = "**" if c["p_holm"] < 0.05 else ""
            lines.append(f"| {c['family']} | {c['task']} | {c['a']} | {c['b']} | {100 * c['delta']:+.2f} | [{100 * c['ci95'][0]:+.2f}, {100 * c['ci95'][1]:+.2f}] | "
                         f"{fp(c['p'])} | {sig}{fp(c['p_holm'])}{sig} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    json.dump(summary, open(out_dir / "summary.json", "w", encoding="utf-8"), indent=1)
    print("\n".join(lines))


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="", help="comma-separated keys of MODELS")
    ap.add_argument("--model-src", action="append", default=[], help="KEY=path_or_repo override (e.g. a local folder)")
    ap.add_argument("--tasks", default="laroseda,offense,moroco,rosts")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="results")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--micro-bs", type=int, default=0, help="gradient accumulation over micro-batches of this size (default: MICRO_BS[model], else none)")
    ap.add_argument("--eval-bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.0, help="override for every model (default: 5e-5 decoders, 3e-5 encoders)")
    ap.add_argument("--lr-decoder", type=float, default=5e-5)
    ap.add_argument("--lr-encoder", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=0, help="override the per-task length")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--limit-train", type=int, default=0, help="smoke test: train on this many examples only")
    ap.add_argument("--tfidf", action="store_true", help="TF-IDF + logistic regression baseline (CPU)")
    ap.add_argument("--aggregate", default="", help="results folder to summarise")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(Path(args.aggregate))
        return
    out = Path(args.out)
    tasks = [t for t in args.tasks.split(",") if t]
    srcs = dict(MODELS)
    for kv in args.model_src:
        k, v = kv.split("=", 1)
        srcs[k] = v
    data = {}
    for t in tasks:
        data[t] = load_task(t)
        print(f"[date] {t}: train {len(data[t]['train']):,} | dev {len(data[t]['dev']):,} | test {len(data[t]['test']):,}", flush=True)
    if args.tfidf:
        for t in tasks:
            f = out / t / "TF-IDF__seed0.json"
            if f.exists():
                continue
            r = run_tfidf(t, data[t])
            f.parent.mkdir(parents=True, exist_ok=True)
            json.dump(r, open(f, "w", encoding="utf-8"))
            print(f"[tfidf] {t}: test {r['test']} | {r['seconds']} s", flush=True)
        return
    import torch
    if args.precision == "auto":
        # bf16 only with native support (Ampere+, compute capability >= 8): torch.cuda.is_bf16_supported() also answers True
        # on a T4 (emulated bf16, slow), so it is not used here
        if torch.cuda.is_available():
            prec = "bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp16"
        else:
            prec = "fp32"
    else:
        prec = args.precision
    print(f"[gpu] {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} | precizie {prec}", flush=True)
    models = [m for m in args.models.split(",") if m]
    for seed in [int(s) for s in args.seeds.split(",") if s != ""]:      # seed-major: a partial run still has whole seeds
        for t in tasks:
            for m in models:
                f = out / t / f"{m}__seed{seed}.json"
                if f.exists():
                    print(f"[skip] {f} există", flush=True)
                    continue
                try:
                    r = finetune(m, srcs[m], t, data[t], seed, args, prec)
                except NonFinite as e:
                    print(f"[fp32] {m} | {t} | seed {seed}: {e}; refac în fp32", flush=True)
                    r = finetune(m, srcs[m], t, data[t], seed, args, "fp32")
                f.parent.mkdir(parents=True, exist_ok=True)
                json.dump(r, open(f, "w", encoding="utf-8"))
                print(f"[gata] {m} | {t} | seed {seed}: test {r['test']} (epoca {r['best_epoch']}, {r['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
