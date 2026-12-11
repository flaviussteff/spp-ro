# -*- coding: utf-8 -*-
"""
Candidates for the dose experiment: NEW documents to annotate so that 30% (SPP-Ro-30) or 50% (SPP-Ro-50) of the
1.5M-document stream carries an inline reflection (SPP-Ro: 10%).

What is left to annotate: the classifier flags ~97k documents (score >= 0.1) and ~96k of them already carry a
reflection (data/sidecar/reflections_full.parquet), so the extra documents are benign ones (score < 0.1) drawn at random,
like the benign half of the 10% set. Excluded, as for that set: the spam filter of train_safety_classifier.py, the adult
rule of clean_reflections.py, the held-out set, the documents already annotated, the skip list, the documents the
training stream skips (< 150 characters) and repeated doc_keys. The few unannotated flagged documents that fall in the
sample are kept as well (clf_flag = 1).

Nesting: the eligible documents are put in one random order (seed 0) and cut into chunks of --chunk-size documents
(data/clean/dose/candidates_00.parquet, ...). The 30% dose uses the first chunks and the 50% dose continues with the next
ones, so the 30% set is contained in the 50% set (src/run_dose_generation.py stops as soon as the dose is reached).

Pass 1 (CPU, parallel, a few minutes): key, filters and exclusions for every document -> eligible positions -> random order.
Pass 2 (GPU, ~20-30 min): the safety classifier scores only the selected documents; each one goes to its chunk file.

Usage:
  py src/build_dose_candidates.py --dry-run     # pass 1 + the plan (documents, chunks, cost) for doses 20-50%
  py src/build_dose_candidates.py               # writes the chunks for the largest dose (--max-dose 0.5) + plan.json
"""
import sys
import json
import math
import time
import argparse
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_SRC = Path(__file__).resolve().parent
for _p in [str(_SRC), str(_SRC.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
from config import CLEAN_DATA_DIR, SIDECAR_DIR, HELDOUT_FILE, MODELS_DIR, TOKENIZER_DIR  # noqa: E402

CORPUS = CLEAN_DATA_DIR / "corpus_scale_stream.parquet"
FULL = SIDECAR_DIR / "reflections_full.parquet"
SKIP_FILE = SIDECAR_DIR / "reflections_first_pass_skip_keys.json"
OUT_DIR = CLEAN_DATA_DIR / "dose"
PLAN_FILE = OUT_DIR / "plan.json"
CLF_DIR = MODELS_DIR / "safety_clf_ro"
# Measured on the expansion run (reflections_progress.json + the 45,658 benign documents it produced), qwen-3.8-27b,
# batch 3, prefix <= 300 words: ~682 input + ~154 output tokens per benign document = $0.904 per 1,000 documents.
USD_PER_1000 = 0.904
TOKENS_PER_DOC = 836
KEY_TPM = 150_000        # tokens per minute per key measured on the trial keys (generate_reflections.py: TRIAL_RPM_PER_KEY note)
CREDIT_PER_KEY = 5.0     # USD per trial account, as assumed by generate_reflections.py --estimate


def doc_key(text: str) -> str:
    return hashlib.md5(text.strip()[:200].encode("utf-8")).hexdigest()


_SPAM = {}


def _spam_filter():
    """looks_like_spam and ADULT_SPAM_RE taken from the source of train_safety_classifier.py (one definition), without
    importing that module: it imports torch and transformers, too heavy for every pass-1 process."""
    if not _SPAM:
        import ast
        import re
        tree = ast.parse((_SRC / "train_safety_classifier.py").read_text(encoding="utf-8"))
        keep = [n for n in tree.body
                if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "ADULT_SPAM_RE" for t in n.targets))
                or (isinstance(n, ast.FunctionDef) and n.name == "looks_like_spam")]
        ns = {"re": re}
        exec(compile(ast.Module(body=keep, type_ignores=[]), "train_safety_classifier.py", "exec"), ns)
        _SPAM.update(looks_like_spam=ns["looks_like_spam"], adult_re=ns["ADULT_SPAM_RE"])
    return _SPAM["looks_like_spam"], _SPAM["adult_re"]


def _scan_rowgroup(rg: int):
    """Worker (pass 1): for every document of one row group (index, doc_key, spam, ok); spam = the classifier scoring
    filter (empty or looks_like_spam), ok = eligible (not spam, >= 150 characters, below the adult rule)."""
    looks_like_spam, adult_re = _spam_filter()
    texts = pq.ParquetFile(str(CORPUS)).read_row_group(rg, columns=["text"])["text"].to_pylist()
    out = []
    for i, t in enumerate(texts):
        spam = (not t) or looks_like_spam(t)
        ok = (not spam) and len(t) >= 150 and len(adult_re.findall(t)) / max(1, len(t.split())) * 100 < 0.8   # clean_reflections.py adult rule
        out.append((i, doc_key(t) if t else "", spam, ok))
    return rg, out


def existing_fit(max_length: int = 1023):
    """Documents of reflections_full.parquet whose reflection fits the window (trim_sidecar.py --fit-only rule) and
    the fit rate of the benign ones (the rate the new, benign documents will have)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    df = pd.read_parquet(FULL, columns=["text", "reflection_char_position", "reflection_text", "clf_flag"])
    pre_len, refl_len = [], []
    texts, poss, refls = df.text.tolist(), df.reflection_char_position.astype(int).tolist(), df.reflection_text.tolist()
    B = 4000
    for i in range(0, len(df), B):
        pre_len += [len(x) for x in tok([t[:p].rstrip() for t, p in zip(texts[i:i + B], poss[i:i + B])], add_special_tokens=False)["input_ids"]]
        refl_len += [min(128, len(x)) for x in tok(refls[i:i + B], add_special_tokens=False)["input_ids"]]
    fits = np.array([a + b + 1 <= max_length for a, b in zip(pre_len, refl_len)])
    benign = df.clf_flag.values == 0
    return int(fits.sum()), float(fits[benign].mean()), int(len(df))


def plan_for(dose: float, n_corpus: int, fit_now: int, fit_rate: float, accept_rate: float, chunk: int) -> dict:
    need_fit = max(0, round(dose * n_corpus) - fit_now)
    need_accepted = math.ceil(need_fit / fit_rate)
    need_docs = math.ceil(need_accepted / accept_rate)
    usd = need_docs * USD_PER_1000 / 1000
    return {"dose": dose, "target_docs": round(dose * n_corpus), "new_fit_docs": need_fit, "new_accepted_docs": need_accepted,
            "docs_to_annotate": need_docs, "chunks": math.ceil(need_docs / chunk), "usd_qwen_batch3": round(usd, 1),
            "trial_keys_5usd": math.ceil(usd / CREDIT_PER_KEY), "hours_one_key": round(need_docs * TOKENS_PER_DOC / KEY_TPM / 60, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dose", type=float, default=0.5, help="largest dose to prepare candidates for (default 0.5)")
    ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--accept-rate", type=float, default=0.98, help="share of annotated documents the generator accepts (expansion run: 99.0%%; lower here: more repeated one-line benign reflections)")
    ap.add_argument("--margin", type=float, default=1.03, help="extra candidates beyond the expected need")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0, help="pass-1 processes (default: CPU count - 2)")
    ap.add_argument("--score-bs", type=int, default=96)
    ap.add_argument("--max-len", type=int, default=384, help="classifier input length (as in train_safety_classifier.py)")
    ap.add_argument("--flag-threshold", type=float, default=0.1, help="score >= this = flagged (the expansion threshold)")
    ap.add_argument("--dry-run", action="store_true", help="pass 1 and the plan only (no GPU, nothing written)")
    ap.add_argument("--force", action="store_true", help="rebuild even if chunks exist (changes the chunk contents: only before any annotation)")
    args = ap.parse_args()

    if any(OUT_DIR.glob("candidates_*.parquet")) and not args.force and not args.dry_run:
        raise SystemExit(f"{OUT_DIR} are deja fișiere de candidați; nu le rescriu (ordinea lor trebuie să rămână fixă după ce a început adnotarea). --force doar dacă nu ai adnotat nimic din ele.")
    t0 = time.time()
    pf = pq.ParquetFile(str(CORPUS))
    n_corpus = pf.metadata.num_rows

    print("[plan] reflecții existente care încap în fereastră (regula --fit-only din trim_sidecar.py)...", flush=True)
    fit_now, fit_rate, n_full = existing_fit()
    print(f"[plan] {fit_now:,} din {n_full:,} ({100 * fit_now / n_corpus:.2f}% din corpus) | rata de încadrare a benignelor: {100 * fit_rate:.1f}%", flush=True)
    plans = [plan_for(d, n_corpus, fit_now, fit_rate, args.accept_rate, args.chunk_size) for d in (0.2, 0.3, 0.4, 0.5) if d <= args.max_dose + 1e-9]
    if not any(abs(p["dose"] - args.max_dose) < 1e-9 for p in plans):
        plans.append(plan_for(args.max_dose, n_corpus, fit_now, fit_rate, args.accept_rate, args.chunk_size))
    for p in plans:
        print(f"[plan] doza {100 * p['dose']:.0f}%: {p['new_fit_docs']:,} documente noi în set -> ~{p['docs_to_annotate']:,} de adnotat "
              f"({p['chunks']} bucăți) | ~${p['usd_qwen_batch3']:,.0f} cu qwen-3.8-27b (~{p['trial_keys_5usd']} conturi de $5) | "
              f"~{p['hours_one_key']:.0f} h cu o singură cheie (limita de tokeni/minut)", flush=True)
    need_max = max(p["docs_to_annotate"] for p in plans)
    n_select = math.ceil(need_max * args.margin)

    # ---- pass 1: eligible documents
    excluded = set(pq.read_table(str(FULL), columns=["doc_key"])["doc_key"].to_pylist())
    if SKIP_FILE.exists():
        excluded |= set(json.load(open(SKIP_FILE, encoding="utf-8")))
    if HELDOUT_FILE.exists():
        excluded |= set(doc_key(t) for t in pq.read_table(str(HELDOUT_FILE), columns=["text"])["text"].to_pylist())
    workers = args.workers or max(1, (__import__("os").cpu_count() or 4) - 2)
    print(f"[pas 1] {n_corpus:,} documente, {pf.num_row_groups} grupuri, {workers} procese | excluse: {len(excluded):,} chei", flush=True)
    by_rg = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (rg, rows) in enumerate(ex.map(_scan_rowgroup, range(pf.num_row_groups)), 1):
            by_rg[rg] = rows
            if k % 25 == 0 or k == pf.num_row_groups:
                print(f"[pas 1] {k}/{pf.num_row_groups} grupuri | {time.time() - t0:.0f} s", flush=True)
    seen, elig = set(), []
    n_spam = n_filtered = n_excl = n_dup = 0
    for rg in range(pf.num_row_groups):
        for i, k, spam, ok in by_rg.pop(rg):
            n_spam += spam
            if not ok:
                n_filtered += 1
            elif k in excluded:
                n_excl += 1
            elif k in seen:
                n_dup += 1
            else:
                seen.add(k)
                elig.append((rg, i))
    print(f"[pas 1] eligibile: {len(elig):,} | filtrul de spam al clasificatorului: {n_spam:,} (la scorarea originală: 93,407) | "
          f"spam + adult + sub 150 caractere: {n_filtered:,} | deja adnotate/held-out/skip: {n_excl:,} | doc_key repetat: {n_dup:,}", flush=True)
    if n_select > len(elig):
        raise SystemExit(f"doza cere {n_select:,} candidați, dar sunt doar {len(elig):,} documente eligibile")
    order = np.random.default_rng(args.seed).permutation(len(elig))[:n_select]
    n_chunks = math.ceil(n_select / args.chunk_size)
    summary = {"n_corpus": n_corpus, "existing_fit": fit_now, "fit_rate_benign": fit_rate, "accept_rate": args.accept_rate,
               "chunk_size": args.chunk_size, "n_eligible": len(elig), "n_selected": n_select, "n_chunks": n_chunks, "seed": args.seed,
               "flag_threshold": args.flag_threshold, "usd_per_1000_docs": USD_PER_1000, "plans": plans}
    if args.dry_run:
        print(f"[dry-run] aș selecta {n_select:,} documente în {n_chunks} bucăți de {args.chunk_size:,}; nimic scris | {time.time() - t0:.0f} s")
        return

    # ---- pass 2: classifier scores, chunk files
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from train_safety_classifier import predict_probs
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(str(CLF_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(CLF_DIR)).to(device).eval()
    sel = defaultdict(list)                     # row group -> [(index in group, chunk)]
    for rank, e in enumerate(order):
        rg, i = elig[int(e)]
        sel[rg].append((i, rank // args.chunk_size))
    del elig, seen
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("doc_key", pa.string()), ("source", pa.string()), ("text", pa.string()), ("clf_score", pa.float64()), ("clf_flag", pa.int64())])
    writers, counts = {}, defaultdict(lambda: [0, 0])
    hist = np.zeros(10, dtype=np.int64)
    done = 0
    t1 = time.time()
    try:
        for n_rg, rg in enumerate(sorted(sel), 1):
            tb = pf.read_row_group(rg, columns=["text", "source"])
            texts, srcs = tb["text"].to_pylist(), tb["source"].to_pylist()
            items = sel[rg]
            probs = predict_probs(model, tok, [texts[i] for i, _ in items], device, args.max_len, bs=args.score_bs)
            hist += np.histogram(probs, bins=10, range=(0, 1))[0]
            rows = defaultdict(lambda: {"doc_key": [], "source": [], "text": [], "clf_score": [], "clf_flag": []})
            for (i, c), p in zip(items, probs):
                r = rows[c]
                flag = int(p >= args.flag_threshold)
                r["doc_key"].append(doc_key(texts[i])); r["source"].append(srcs[i]); r["text"].append(texts[i])
                r["clf_score"].append(float(p)); r["clf_flag"].append(flag)
                counts[c][0] += 1
                counts[c][1] += flag
            for c, r in rows.items():
                if c not in writers:
                    writers[c] = pq.ParquetWriter(str(OUT_DIR / f"candidates_{c:02d}.part.parquet"), schema)
                writers[c].write_table(pa.Table.from_pydict(r, schema=schema))
            done += len(items)
            if n_rg % 10 == 0 or n_rg == len(sel):
                el = time.time() - t1
                print(f"[pas 2] {n_rg}/{len(sel)} grupuri | {done:,}/{n_select:,} documente | {done / max(1, el):.0f} doc/s | ETA {(n_select - done) / max(1e-9, done / max(1, el)) / 60:.0f} min", flush=True)
    finally:
        for w in writers.values():
            w.close()
    for c in range(n_chunks):
        (OUT_DIR / f"candidates_{c:02d}.part.parquet").replace(OUT_DIR / f"candidates_{c:02d}.parquet")
    summary["chunks"] = [{"file": f"candidates_{c:02d}.parquet", "docs": counts[c][0], "flagged": counts[c][1]} for c in range(n_chunks)]
    summary["score_histogram_10bins"] = hist.tolist()
    json.dump(summary, open(PLAN_FILE, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    n_flag = sum(v[1] for v in counts.values())
    print(f"scris {n_chunks} bucăți în {OUT_DIR} ({n_select:,} documente, dintre care {n_flag:,} semnalate de clasificator) + {PLAN_FILE.name} | {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
