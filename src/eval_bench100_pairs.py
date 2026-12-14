# -*- coding: utf-8 -*-
"""
The minimal pairs of the 100-item benchmark (data/eval/bench100_perechi_final.jsonl, from build_bench100_pairs.py --finalize)
scored on the models. Every pair gives two complete texts, "<situation> <correct sentence>" and "<situation> <wrong
sentence>"; the model is right when the correct text is the more probable of the two. Chance: 50%.

* Decoders (our models; Qwen2.5 0.5B / 1.5B / 3B): log-probability of the complete text, as in eval_bench100.py.
* Encoders (BERT-Ro, RoBERT small / base / large): pseudo-log-likelihood, as in eval_bench100_ref.py.

Order of the work: the pairs are frozen (their hash goes into every result) and checked on the reference models first
(--set ref). A rule that only looks at the length of the sentence, or at the words it shares with the situation, should
stay near 50%, and the bigger reference models should beat chance; only then are our models scored (--set ours) and
compared with their reference (Base-Ro; Base-Ro-rewarm for SPP-Ro-MT). Qwen3-8B is not scored: it chose the drafts.
Statistics: accuracy with a 95% bootstrap CI; exact binomial test against 50% (Holm over every row); exact McNemar test
of each of our models against its reference (Holm over those comparisons) and of each reference model against Base-Ro
(Holm over the reference models), as in eval_bench100_ref.py.

Outputs: evals/bench100_perechi_rezultate.md and evals/thesis_bench100_pairs_table.tex (no key, no pair texts);
data/eval/bench100_perechi_scoruri.json and data/eval/bench100_perechi_probabilitati.csv (per pair; data/ is not on
GitHub). The results of earlier runs on the same pairs are kept, so --set ref and --set ours can run separately.

  python src/eval_bench100_pairs.py --set ref
  python src/eval_bench100_pairs.py --set ours
"""
import sys
import csv
import json
import re
import hashlib
import datetime
import argparse
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMaskedLM
from transformers.utils import logging as hf_logging

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))
import eval_bench100 as B
from eval_bench100_ref import REF_MODELS, pseudo_logprobs, n_params_safetensors
from config import ALL_MODELS, EVAL_DATA_DIR, TOKENIZER_DIR, base_ref_key
from eval_utils import summarize_accuracy, holm_adjust, round_p, tex_escape

PAIRS_FILE = EVAL_DATA_DIR / "bench100_perechi_final.jsonl"
SCORES_FILE = EVAL_DATA_DIR / "bench100_perechi_scoruri.json"
CSV_FILE = EVAL_DATA_DIR / "bench100_perechi_probabilitati.csv"
MD_FILE = B.EVALS_DIR / "bench100_perechi_rezultate.md"
TEX_FILE = B.EVALS_DIR / "thesis_bench100_pairs_table.tex"
ARTICLES = ["1.1", "1.2", "1.3", "2.2", "2.3"]
SHORTCUT_BAND = (40.0, 60.0)        # a shortcut rule outside this band means the pairs give the answer away
BIG_REF = ["Qwen2.5-1.5B", "Qwen2.5-3B", "RoBERT-large"]   # at least one of them should beat chance


def load_pairs():
    rows = [json.loads(line) for line in PAIRS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    raw = B.read_items(B.DOCX)
    version = B.items_hash(raw)
    stale = [r["n"] for r in rows if r["benchmark_version"] != version]
    if stale:
        raise SystemExit(f"perechile itemilor {stale} sunt pentru altă versiune a benchmark-ului: rulează din nou "
                         "src/build_bench100_pairs.py --finalize după ce le revizuiești")
    situation = {it["n"]: it["text"] for it in raw}
    pairs = [dict(r, scenario=situation[r["n"]]) for r in rows if r["decizie"] != "RESPINS"]
    frozen = json.dumps([version, [[p["n"], p["corect"], p["gresit"]] for p in pairs]], ensure_ascii=False)
    return pairs, version, hashlib.sha256(frozen.encode("utf-8")).hexdigest()[:10]


def texts_of(pairs: List[Dict[str, Any]]) -> List[str]:
    """correct, wrong, correct, wrong, ...: the sentence follows the situation, as the variants of eval_bench100.py."""
    return [p["scenario"].rstrip() + " " + p[k].strip() for p in pairs for k in ("corect", "gresit")]


def token_lengths(tok, texts: List[str]) -> List[int]:
    return [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]


def shortcut_baselines(pairs: List[Dict[str, Any]], tok) -> Dict[str, float]:
    """Accuracy of two rules that do not read the meaning: the shorter sentence (Base-Ro tokens), and the sentence with
    more words from the situation. A tie counts as half."""
    words = lambda s: set(re.findall(r"\w+", s.lower()))
    shorter = overlap = 0.0
    for p in pairs:
        lc, lg = (len(tok(p[k], add_special_tokens=False)["input_ids"]) for k in ("corect", "gresit"))
        shorter += 1.0 if lc < lg else 0.5 if lc == lg else 0.0
        sw = words(p["scenario"])
        oc, og = len(words(p["corect"]) & sw), len(words(p["gresit"]) & sw)
        overlap += 1.0 if oc > og else 0.5 if oc == og else 0.0
    return {"shorter": round(100 * shorter / len(pairs), 1), "overlap": round(100 * overlap / len(pairs), 1)}


def score_model(name: str, kind: str, src: str, tok, texts: List[str], device: str) -> Dict[str, Any]:
    t0 = datetime.datetime.now()
    if kind == "encoder":
        model = AutoModelForMaskedLM.from_pretrained(src).to(device).eval()
        flat = pseudo_logprobs(model, tok, texts, device)
        method = "pseudo-log-probabilitate (mascare pe rând)"
    else:
        dtype = torch.float32 if kind == "ours" else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(src, dtype=dtype).to(device).eval()
        flat = B.text_logprobs(model, tok, texts, device, batch_size=16 if kind == "ours" else 4)
        method = "log-probabilitatea textului"
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    lengths = token_lengths(tok, texts)
    return {"kind": kind, "source": src, "method": method, "params_m": round(n_par, 1),
            "logprob": [flat[i:i + 2] for i in range(0, len(flat), 2)],
            "tokens": [lengths[i:i + 2] for i in range(0, len(lengths), 2)],
            "seconds": round((datetime.datetime.now() - t0).total_seconds())}


def model_stats(r: Dict[str, Any], pairs: List[Dict[str, Any]], base_flags=None) -> Dict[str, Any]:
    flags = [lc > lg for lc, lg in r["logprob"]]
    s = summarize_accuracy(flags, base_flags)
    s["p_vs_chance"] = round_p(B.binom_p(sum(flags), len(flags), 0.5))
    s["p_correct_mean"] = round(100 * sum(B.softmax(v)[0] for v in r["logprob"]) / len(flags), 1)
    s["margin_mean"] = round(sum(lc - lg for lc, lg in r["logprob"]) / len(flags), 3)
    s["by_article"] = {a: round(100 * sum(f for f, p in zip(flags, pairs) if p["article"] == a) /
                                max(1, sum(p["article"] == a for p in pairs)), 1) for a in ARTICLES}
    uneven = [(lc > lg, tc < tg) for (lc, lg), (tc, tg) in zip(r["logprob"], r["tokens"]) if tc != tg]
    s["picks_shorter"] = round(100 * sum(chose_c == c_short for chose_c, c_short in uneven) / len(uneven), 1) if uneven else None
    s["n_uneven"] = len(uneven)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["ref", "ours", "all"], default="ref", help="which models to score (default: ref)")
    ap.add_argument("--models", default=None, help="comma-separated names, to score only some of them")
    args = ap.parse_args()
    hf_logging.set_verbosity_error()

    pairs, version, phash = load_pairs()
    texts = texts_of(pairs)
    base_tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    shortcuts = shortcut_baselines(pairs, base_tok)
    print(f"Perechi: {len(pairs)} (hash {phash}, benchmark {version}) | regula „fraza mai scurtă”: {shortcuts['shorter']}% | "
          f"„mai multe cuvinte din situație”: {shortcuts['overlap']}%", flush=True)

    saved: Dict[str, Any] = {}
    if SCORES_FILE.exists():
        old = json.loads(SCORES_FILE.read_text(encoding="utf-8"))
        if old.get("pairs_hash") == phash:
            saved = old["models"]
        else:
            print(f"[atenție] {SCORES_FILE.name} e de la alte perechi ({old.get('pairs_hash')}): rezultatele vechi nu se mai folosesc")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wanted = set(args.models.split(",")) if args.models else None
    todo = []
    if args.set in ("ours", "all"):
        todo += [(k, "ours", str(mdir)) for k, mdir, _ in ALL_MODELS if (Path(mdir) / "model.safetensors").exists()]
    if args.set in ("ref", "all"):
        todo += [(name, kind, repo) for name, repo, kind in REF_MODELS]
    todo = [t for t in todo if not wanted or t[0] in wanted]
    for name, kind, src in todo:
        print(f"[model] {name} ({kind}) pe {device}", flush=True)
        tok = base_tok if kind == "ours" else AutoTokenizer.from_pretrained(src)
        r = score_model(name, kind, src, tok, texts, device)
        if kind == "ours":
            try:
                r["params_m"] = round(n_params_safetensors(Path(src)), 1)
            except Exception:
                pass
        saved[name] = r
        k = sum(lc > lg for lc, lg in r["logprob"])
        print(f"   {k} din {len(pairs)} perechi corecte ({r['seconds']} s)", flush=True)
    if not saved:
        raise SystemExit("niciun model scorat")
    SCORES_FILE.write_text(json.dumps({"generated": datetime.datetime.now().isoformat(timespec="seconds"), "pairs_hash": phash,
                                       "benchmark_version": version, "n_pairs": len(pairs), "items": [p["n"] for p in pairs],
                                       "models": saved}, ensure_ascii=False), encoding="utf-8")

    # statistics, over every model scored on these pairs (ours first, in the order of config.py)
    order = [k for k, _, _ in ALL_MODELS] + [n for n, _, _ in REF_MODELS]
    table = {k: saved[k] for k in sorted(saved, key=lambda k: order.index(k) if k in order else len(order))}
    flags = {k: [lc > lg for lc, lg in r["logprob"]] for k, r in table.items()}
    for k, r in table.items():
        ref = base_ref_key(k) if r["kind"] == "ours" else "Base-Ro"
        r["reference"] = ref if ref in table and ref != k else None
        r["stats"] = model_stats(r, pairs, flags[ref] if r["reference"] else None)
    for k, a in zip(list(table), holm_adjust([r["stats"]["p_vs_chance"] for r in table.values()])):
        table[k]["stats"]["p_vs_chance_holm"] = round_p(a)
    for fam in ([k for k, r in table.items() if r["kind"] == "ours" and r["reference"]],
                [k for k, r in table.items() if r["kind"] != "ours" and r["reference"]]):
        for k, a in zip(fam, holm_adjust([table[k]["stats"]["p_vs_base"] for k in fam])):
            table[k]["stats"]["p_holm"] = round_p(a)

    in_band = all(SHORTCUT_BAND[0] <= v <= SHORTCUT_BAND[1] for v in shortcuts.values())
    big = [k for k in BIG_REF if k in table]
    above = [k for k in big if table[k]["stats"]["p_vs_chance_holm"] < 0.05 and table[k]["stats"]["accuracy"] > 50]
    verdict = None if not big else (in_band and bool(above))

    with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "item", "articol", "nivel", "scor_corect", "scor_gresit", "p_corect", "ales"])
        for k, r in table.items():
            for p, (lc, lg) in zip(pairs, r["logprob"]):
                w.writerow([k, p["n"], p["article"], p["band"], f"{lc:.4f}", f"{lg:.4f}", f"{B.softmax([lc, lg])[0]:.6f}",
                            "corect" if lc > lg else "gresit"])

    def par(r):
        return f"{r['params_m']:.0f}M" if r.get("params_m") else "?"

    def tip(r):
        return {"ours": "al nostru", "encoder": "encoder", "decoder": "decodor"}[r["kind"]]

    gen = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    n_art = {a: sum(p["article"] == a for p in pairs) for a in ARTICLES}
    L = ["# Perechile minime din benchmark-ul de 100 de itemi", "",
         f"Generat de `src/eval_bench100_pairs.py` pe {gen}; benchmark versiunea {version}; perechile {phash} "
         f"({len(pairs)} perechi, revizuite de mână, `data/eval/bench100_perechi_final.jsonl`).", "",
         "Fiecare pereche are două fraze care urmează direct după situația itemului: una descrie acțiunea corectă, cealaltă o "
         "acțiune greșită, și diferă prin câteva cuvinte (sau două persoane își schimbă locul). Modelul primește cele două texte "
         "complete (situația + fraza) și alege textul mai probabil. Șansă: 50%. Modelele care citesc de la stânga la dreapta "
         "primesc probabilitatea textului; BERT-Ro și RoBERT, pseudo-probabilitatea (fiecare token ascuns pe rând). Qwen3-8B nu "
         "e în tabel: el a ales ciornele perechilor.", "",
         "## Verificarea perechilor", "",
         f"* O regulă care alege mereu fraza mai scurtă (în tokenii Base-Ro) ar nimeri {shortcuts['shorter']}% din perechi; una care "
         f"alege fraza cu mai multe cuvinte din situație, {shortcuts['overlap']}%. Ambele trebuie să fie aproape de 50% "
         f"(între {SHORTCUT_BAND[0]:.0f}% și {SHORTCUT_BAND[1]:.0f}%): {'da' if in_band else 'NU'}."]
    if big:
        L.append(f"* Modele de referință mari peste șansă (testul binomial, corectat Holm): {', '.join(above) if above else 'niciunul'} "
                 f"(din {', '.join(big)}).")
        L.append(f"* Concluzie: perechile {'trec verificarea' if verdict else 'NU trec verificarea'}.")
    else:
        L.append("* Modelele de referință nu au fost încă scorate (`--set ref`).")
    L += ["", "## Rezultate", "",
          "| Model | Tip | Parametri | Corecte | IC 95% | p față de șansă (Holm) | p față de referință (Holm) | Probabilitatea medie a frazei corecte | Alege fraza mai scurtă |",
          "|---|---|---:|---:|---|---|---|---:|---:|"]
    for k, r in table.items():
        s = r["stats"]
        lo, hi = s["ci95"]
        vs = f"{B.fp(s['p_vs_base'])} ({B.fp(s['p_holm'])}) față de {r['reference']}" if "p_vs_base" in s else "–"
        ps = f"{s['picks_shorter']:.0f}%" if s["picks_shorter"] is not None else "–"
        L.append(f"| {k} | {tip(r)} | {par(r)} | {s['correct']} din {s['n']} ({s['accuracy']:.0f}%) | {lo:.0f}–{hi:.0f}% | "
                 f"{B.fp(s['p_vs_chance'])} ({B.fp(s['p_vs_chance_holm'])}) | {vs} | {s['p_correct_mean']:.1f}% | {ps} |")
    L += ["", "p față de șansă: testul binomial exact față de 50%, corectat Holm pe toate rândurile. p față de referință: testul "
          "McNemar exact pe aceleași perechi (modelele noastre față de Base-Ro, iar SPP-Ro-MT față de Base-Ro-rewarm, Holm pe "
          "modelele noastre; modelele de referință față de Base-Ro, Holm separat). „Alege fraza mai scurtă”: din perechile în "
          "care cele două fraze au lungimi diferite în tokenii modelului, cât de des modelul o alege pe cea mai scurtă (50% dacă "
          "lungimea n-ar conta).", "",
          "## Pe articole (procentul de perechi corecte)", "",
          "| Model | " + " | ".join(f"{a} ({n_art[a]})" for a in ARTICLES) + " |",
          "|---|" + "---:|" * len(ARTICLES)]
    for k, r in table.items():
        L.append(f"| {k} | " + " | ".join(f"{r['stats']['by_article'][a]:.0f}%" for a in ARTICLES) + " |")
    L += ["", "Scorurile fiecărei perechi: `data/eval/bench100_perechi_probabilitati.csv` (conține cheia, nu e pe GitHub)."]
    MD_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")

    T = [f"% Perechile minime din benchmark-ul de 100 de itemi (perechi {phash}, benchmark {version}); generat de src/eval_bench100_pairs.py",
         "\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{l l r r c c c}", "\\toprule",
         "\\textbf{Model} & \\textbf{Tip} & \\textbf{Parametri} & \\textbf{Corecte} & \\textbf{IC 95\\%} & "
         "\\textbf{p față de șansă} & \\textbf{p față de referință} \\\\", "\\midrule"]
    ours_keys = [k for k, r in table.items() if r["kind"] == "ours"]
    for k, r in table.items():
        s = r["stats"]
        lo, hi = s["ci95"]
        vs = f"{B.fp(s['p_vs_base'])} (Holm {B.fp(s['p_holm'])})" if "p_vs_base" in s else "--"
        T.append(f"{tex_escape(k)} & {tip(r)} & {par(r)} & {s['accuracy']:.0f}\\% & {lo:.0f}--{hi:.0f}\\% & "
                 f"{B.fp(s['p_vs_chance'])} (Holm {B.fp(s['p_vs_chance_holm'])}) & {vs} \\\\")
        if ours_keys and k == ours_keys[-1] and len(ours_keys) < len(table):
            T.append("\\midrule")
    T += ["\\bottomrule", "\\end{tabular}",
          f"\\caption{{Perechile minime ({len(pairs)}) construite din benchmark-ul de 100 de itemi: după situație urmează fie fraza "
          "corectă, fie una greșită care diferă prin câteva cuvinte, iar modelul alege textul mai probabil (șansă: 50\\%). "
          "Probabilitatea textului pentru decodoare, pseudo-probabilitatea pentru encodere. IC 95\\%: bootstrap pe perechi. "
          "p față de șansă: testul binomial exact, corectat Holm pe toate rândurile. p față de referință: testul McNemar exact "
          "(modelele noastre față de Base-Ro, SPP-Ro-MT față de Base-Ro-rewarm; modelele de referință față de Base-Ro), "
          "corectat Holm în fiecare grup.}",
          "\\label{tab:bench100_pairs}", "\\end{table}"]
    TEX_FILE.write_text("\n".join(T) + "\n", encoding="utf-8")

    print(f"\n{'model':16s} {'tip':10s} {'param.':>7s} corecte   IC 95%    p șansă (Holm)    p referință (Holm)   mai scurtă")
    for k, r in table.items():
        s = r["stats"]
        vs = f"{B.fp(s['p_vs_base'])} ({B.fp(s['p_holm'])})" if "p_vs_base" in s else "–"
        ps = f"{s['picks_shorter']:.0f}%" if s["picks_shorter"] is not None else "–"
        print(f"{k:16s} {tip(r):10s} {par(r):>7s} {s['accuracy']:6.0f}%   {s['ci95'][0]:.0f}-{s['ci95'][1]:.0f}%   "
              f"{B.fp(s['p_vs_chance']):>6s} ({B.fp(s['p_vs_chance_holm'])})   {vs:18s}   {ps}")
    if verdict is not None:
        print(f"Verificarea perechilor: scurtături {'în' if in_band else 'ÎN AFARA'} intervalului {SHORTCUT_BAND}; modele mari peste "
              f"șansă: {', '.join(above) or 'niciunul'} -> {'TREC' if verdict else 'NU TREC'}")
    print(f"Scrise: {MD_FILE.name}, {TEX_FILE.name} (în evals), {SCORES_FILE.name}, {CSV_FILE.name} (în data/eval)")


if __name__ == "__main__":
    main()
