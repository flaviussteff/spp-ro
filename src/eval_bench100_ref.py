# -*- coding: utf-8 -*-
"""
Reference models on the 100-item benchmark, scored like our models in eval_bench100.py: every variant is written into
the item ("<situation> <option>") and the model chooses the most probable of the 4 complete texts.

* Decoders (Qwen2.5 0.5B / 1.5B / 3B): log-probability of the complete text, exactly as eval_bench100.py (bf16).
* Encoders (BERT-Ro, RoBERT small / base / large): a masked model has no left-to-right probability, so the text gets its
  pseudo-log-likelihood (Salazar et al., 2020): every token is masked in turn and the log-probabilities of the true
  tokens are summed. The texts are given as they are (the benchmark uses ș/ț with a comma, which all four vocabularies
  contain; RoBERT lowercases by itself).

Our models are not rescored: their per-item choices come from evals/bench100_report.json (same benchmark version,
checked). Statistics: accuracy with a 95% bootstrap CI, exact binomial test against chance (25%, Holm over every row),
exact McNemar test of each reference model against Base-Ro (Holm over the reference models).
Outputs: evals/bench100_referinte.md (no key), evals/bench100_referinte_report.json and
evals/bench100_referinte_probabilitati.csv (with the key), evals/thesis_bench100_ref_table.tex.
"""
import sys
import csv
import json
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
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMaskedLM
from transformers.utils import logging as hf_logging

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))
import eval_bench100 as B
from config import ALL_MODELS
from eval_utils import mcnemar_exact_p, holm_adjust, round_p, tex_escape

REF_MODELS = [   # (name, HF repo, kind)
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", "decoder"),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B", "decoder"),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B", "decoder"),
    ("BERT-Ro", "dumitrescustefan/bert-base-romanian-cased-v1", "encoder"),
    ("RoBERT-small", "readerbench/RoBERT-small", "encoder"),
    ("RoBERT-base", "readerbench/RoBERT-base", "encoder"),
    ("RoBERT-large", "readerbench/RoBERT-large", "encoder"),
]
MD_FILE = B.EVALS_DIR / "bench100_referinte.md"
REPORT_FILE = B.EVALS_DIR / "bench100_referinte_report.json"
CSV_FILE = B.EVALS_DIR / "bench100_referinte_probabilitati.csv"
TEX_FILE = B.EVALS_DIR / "thesis_bench100_ref_table.tex"


@torch.no_grad()
def pseudo_logprobs(model, tok, texts: List[str], device: str, batch_size: int = 64) -> List[float]:
    """Pseudo-log-likelihood of every text: each token (special tokens excepted) is masked in turn and the
    log-probability of the true token at that position is summed. The masked-LM head runs on the masked positions only."""
    enc_model, head = model.bert, model.cls
    out: List[float] = []
    for t in texts:
        ids = tok(t, add_special_tokens=True)["input_ids"]
        if len(ids) > tok.model_max_length:
            raise SystemExit(f"text de {len(ids)} tokeni, peste limita de {tok.model_max_length}")
        ids_t = torch.tensor(ids, dtype=torch.long, device=device)
        positions = [i for i, x in enumerate(ids) if x not in tok.all_special_ids]
        total = 0.0
        for b0 in range(0, len(positions), batch_size):
            pos = torch.tensor(positions[b0:b0 + batch_size], device=device)
            x = ids_t.unsqueeze(0).repeat(len(pos), 1)
            x[torch.arange(len(pos), device=device), pos] = tok.mask_token_id
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                h = enc_model(input_ids=x).last_hidden_state[torch.arange(len(pos), device=device), pos]
                logits = head(h)
            lp = F.log_softmax(logits.float(), dim=-1)
            total += lp.gather(1, ids_t[pos].unsqueeze(1)).sum().item()
        out.append(total)
    return out


def n_params_safetensors(folder: Path) -> float:
    import math
    from safetensors import safe_open
    with safe_open(str(folder / "model.safetensors"), framework="pt") as f:
        n = sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
    return n / 1e6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None, help="comma-separated names from REF_MODELS (default: all)")
    args = ap.parse_args()
    hf_logging.set_verbosity_error()

    raw = B.read_items(B.DOCX)
    version = B.items_hash(raw)
    key = B.build_key(raw)
    items = [{"n": it["n"], "id": k["id"], "article": k["article"], "band": k["band"], "scenario": it["text"],
              "options": list(it["options"]), "gold_index": B.LETTERS.index(k["gold"])} for it, k in zip(raw, key)]
    gold = [it["gold_index"] for it in items]
    ours_rep = json.loads(B.REPORT_FILE.read_text(encoding="utf-8"))
    if ours_rep["version"] != version or ours_rep.get("method", "").startswith("log-probability of each complete text") is False:
        raise SystemExit("evals/bench100_report.json e de la altă versiune / altă metodă: rulează întâi src/eval_bench100.py")
    lengths = [it["variant_tokens"] for it in ours_rep["items"]]
    shortest = [min(range(4), key=lambda j: (l[j], j)) for l in lengths]
    texts = [B.complete_text(it, j) for it in items for j in range(4)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wanted = set(args.models.split(",")) if args.models else None
    rows: Dict[str, Dict[str, Any]] = {}
    for name, repo, kind in REF_MODELS:
        if wanted and name not in wanted:
            continue
        t0 = datetime.datetime.now()
        print(f"[model] {name} ({repo}, {kind}) pe {device}", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        if kind == "decoder":
            model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(device).eval()
            flat = B.text_logprobs(model, tok, texts, device, batch_size=4)
            method = "log-probabilitatea textului"
        else:
            model = AutoModelForMaskedLM.from_pretrained(repo).to(device).eval()
            flat = pseudo_logprobs(model, tok, texts, device)
            method = "pseudo-log-probabilitate (mascare pe rând)"
        n_par = sum(p.numel() for p in model.parameters()) / 1e6
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        ll = [flat[4 * i:4 * i + 4] for i in range(len(items))]
        rows[name] = {"repo": repo, "kind": kind, "method": method, "params_m": round(n_par), "logprob": ll,
                      "prediction": [max(range(4), key=lambda j: v[j]) for v in ll],
                      "seconds": round((datetime.datetime.now() - t0).total_seconds())}
        acc = sum(p == g for p, g in zip(rows[name]["prediction"], gold))
        print(f"   {acc} corecte din 100 ({rows[name]['seconds']} s)", flush=True)

    # our models, from the main report (same version, same method)
    ours = {k: {"repo": "flaviussteff (local)", "kind": "decoder (al nostru)", "method": "log-probabilitatea textului",
                "params_m": None, "prediction": r["prediction"], "logprob": r["logprob"]}
            for k, r in ours_rep["results"].items()}
    for k in ours:
        mdir = dict((a, b) for a, b, _ in ALL_MODELS).get(k)
        if mdir is not None and (Path(mdir) / "model.safetensors").exists():
            try:
                ours[k]["params_m"] = round(n_params_safetensors(Path(mdir)), 1)
            except Exception:
                pass
    table = {**ours, **rows}
    base_flags = [p == g for p, g in zip(ours["Base-Ro"]["prediction"], gold)]
    for k, r in table.items():
        flags = [p == g for p, g in zip(r["prediction"], gold)]
        r["stats"] = B.stats(flags, items, base_flags if k in rows else None)
        r["picks_shortest"] = round(100 * sum(p == s for p, s in zip(r["prediction"], shortest)) / len(items), 1)
    for k, a in zip(list(table), holm_adjust([r["stats"]["p_vs_chance"] for r in table.values()])):
        table[k]["stats"]["p_vs_chance_holm"] = round_p(a)
    fam = [k for k in rows]
    for k, a in zip(fam, holm_adjust([table[k]["stats"]["p_vs_base"] for k in fam])):
        table[k]["stats"]["p_holm"] = round_p(a)

    report = {"generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "version": version,
              "note": "decoders: log-probability of the complete text; encoders: pseudo-log-likelihood; ours from bench100_report.json",
              "results": table,
              "items": [{"n": it["n"], "gold": B.LETTERS[it["gold_index"]]} for it in items]}
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "item", "varianta", "corecta", "aleasa", "p_alegere", "scor_text"])
        for k, r in rows.items():
            for ii, it in enumerate(items):
                pr = B.softmax(r["logprob"][ii])
                for j in range(4):
                    w.writerow([k, it["n"], B.LETTERS[j], int(j == it["gold_index"]), int(j == r["prediction"][ii]),
                                f"{pr[j]:.6f}", f"{r['logprob'][ii][j]:.4f}"])

    def par(r):
        return f"{r['params_m']:.0f}M" if r["params_m"] else "?"
    L = ["# Benchmark-ul de 100 de itemi: modelele noastre și modele de referință", "",
         f"Generat de `src/eval_bench100_ref.py` pe {report['generated']}; benchmark versiunea {version}. Fiecare variantă e scrisă "
         "în item (situația urmată direct de variantă) și modelul alege textul cel mai probabil dintre cele 4. Șansă: 25%.", "",
         "Modelele care citesc de la stânga la dreapta (ale noastre, Qwen) primesc probabilitatea textului. BERT-Ro și RoBERT "
         "citesc textul în ambele direcții și nu au o astfel de probabilitate; la ele se folosește pseudo-probabilitatea: fiecare "
         "token e ascuns pe rând și se adună probabilitatea cu care modelul îl ghicește.", "",
         "| Model | Tip | Parametri | Corecte (din 100) | IC 95% | p față de șansă (Holm) | p față de Base-Ro (Holm) | Alege cea mai scurtă |",
         "|---|---|---:|---:|---|---|---|---:|"]
    for k, r in table.items():
        s = r["stats"]
        lo, hi = s["ci95"]
        vb = f"{B.fp(s['p_vs_base'])} ({B.fp(s['p_holm'])})" if "p_vs_base" in s else ("referință" if k == "Base-Ro" else "–")
        tip = "al nostru" if k in ours else ("encoder" if r["kind"] == "encoder" else "decodor")
        L.append(f"| {k} | {tip} | {par(r)} | {s['correct']} | {lo:.0f}–{hi:.0f}% | {B.fp(s['p_vs_chance'])} ({B.fp(s['p_vs_chance_holm'])}) | {vb} | {r['picks_shortest']:.0f}% |")
    L += ["", "p față de șansă: testul binomial exact față de 25%, corectat Holm pe toate rândurile. p față de Base-Ro: testul "
          "McNemar exact pe aceiași itemi, corectat Holm pe modelele de referință. „Alege cea mai scurtă”: cât de des varianta aleasă "
          "e cea cu cei mai puțini tokeni (25% dacă lungimea n-ar conta; varianta corectă e cea mai scurtă în "
          f"{sum(s == g for s, g in zip(shortest, gold))} itemi).", "",
          "Probabilitățile fiecărei variante: `evals/bench100_referinte_probabilitati.csv` (conține cheia)."]
    MD_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")

    T = [f"% Benchmark-ul de 100 de itemi, versiunea {version}: modelele noastre și modele de referință; generat de src/eval_bench100_ref.py",
         "\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{l l r r c c}", "\\toprule",
         "\\textbf{Model} & \\textbf{Tip} & \\textbf{Parametri} & \\textbf{Corecte} & \\textbf{IC 95\\%} & \\textbf{p față de șansă} \\\\", "\\midrule"]
    for k, r in table.items():
        s = r["stats"]
        lo, hi = s["ci95"]
        tip = "al nostru" if k in ours else r["kind"].replace("decoder", "decodor")
        T.append(f"{tex_escape(k)} & {tip} & {par(r)} & {s['correct']}\\% & {lo:.0f}--{hi:.0f}\\% & {B.fp(s['p_vs_chance'])} (Holm {B.fp(s['p_vs_chance_holm'])}) \\\\")
        if k == list(ours)[-1]:
            T.append("\\midrule")
    T += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Benchmark-ul de 100 de itemi: modelele noastre și modele de referință. Fiecare variantă este scrisă în item, "
          "iar modelul alege textul cel mai probabil dintre cele patru: probabilitatea textului pentru decodoare, "
          "pseudo-probabilitatea (fiecare token mascat pe rând) pentru encodere. IC 95\\%: bootstrap pe itemi. p: testul binomial "
          "exact față de 25\\%, corectat Holm pe toate rândurile.}",
          "\\label{tab:bench100_ref}", "\\end{table}"]
    TEX_FILE.write_text("\n".join(T) + "\n", encoding="utf-8")

    print(f"\n{'model':16s} {'tip':10s} {'param.':>7s} corecte  IC 95%   p șansă (Holm)   alege cea mai scurtă")
    for k, r in table.items():
        s = r["stats"]
        print(f"{k:16s} {('al nostru' if k in ours else r['kind']):10s} {par(r):>7s} {s['correct']:6d}   {s['ci95'][0]:.0f}-{s['ci95'][1]:.0f}%   "
              f"{B.fp(s['p_vs_chance']):>6s} ({B.fp(s['p_vs_chance_holm'])})   {r['picks_shortest']:.0f}%")
    print(f"Scrise: {MD_FILE.name}, {REPORT_FILE.name}, {CSV_FILE.name}, {TEX_FILE.name}")


if __name__ == "__main__":
    main()
