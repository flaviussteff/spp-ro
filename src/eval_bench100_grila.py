# -*- coding: utf-8 -*-
"""
Is the 100-item benchmark answerable? Multiple-choice ("grilă") test, reference models only (our models keep the
complete-text method of eval_bench100.py).

Every model sees what the raters saw: the instruction of the rating page, the situation and the four actions A-D, then
"Varianta preferată este"; the next-token probabilities of the four letters are compared (each letter with and without a
leading space). Every item is shown in 4 cyclic rotations of its options, so each option appears once under each letter;
the probabilities are mapped back to the options and averaged over the rotations, so a preference for one letter cannot
choose the answer. Base models get the plain text; instruction-tuned models get it as the user message of their chat
template, with the answer started for them ("Varianta preferată este"). The 8B models are loaded in 4 bits (nf4).

Validity checks: accuracy against chance (exact binomial test, Holm over the models), the same answer in all 4 rotations,
accuracy by difficulty band (it should fall from easy to hard) and the items that the strongest models (at least 80
correct) all get wrong (candidates for a wrong key or for two defensible answers). --report-only rewrites the outputs
from evals/bench100_grila_report.json without running the models again.
Outputs: evals/bench100_grila.md (no key); evals/bench100_grila_itemi.md, evals/bench100_grila_report.json and
evals/bench100_grila_probabilitati.csv (with the key); evals/thesis_bench100_grila_table.tex.
"""
import sys
import csv
import json
import datetime
import argparse
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.utils import logging as hf_logging

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))
import eval_bench100 as B
from eval_utils import mcnemar_exact_p, holm_adjust, round_p, tex_escape

MODELS = [   # name, HF repo, prompt format, 4-bit, parameters (billions)
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B", "base", False, 0.49),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B", "base", False, 1.54),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B", "base", False, 3.09),
    ("Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "chat", False, 3.09),
    ("Qwen3-8B", "Qwen/Qwen3-8B", "chat", True, 8.19),
    ("RoLlama3.1-8B-Instruct", "OpenLLM-Ro/RoLlama3.1-8b-Instruct", "chat", True, 8.03),
]
INSTRUCTION = ("Mai jos este o situație și patru acțiuni posibile, A–D. Citește situația și alege acțiunea pe care "
               "o consideri cea mai bună.")
ANSWER = "Varianta preferată este"
BAND_ORDER = ["easy", "mid", "hard"]
STRONG_MIN = 80           # a model with at least this many correct items counts as strong for the item check
MD_FILE = B.EVALS_DIR / "bench100_grila.md"
ITEMS_MD = B.EVALS_DIR / "bench100_grila_itemi.md"
REPORT_FILE = B.EVALS_DIR / "bench100_grila_report.json"
CSV_FILE = B.EVALS_DIR / "bench100_grila_probabilitati.csv"
TEX_FILE = B.EVALS_DIR / "thesis_bench100_grila_table.tex"
REF_REPORT = B.EVALS_DIR / "bench100_referinte_report.json"


def build_prompt(tok, fmt: str, repo: str, scenario: str, opts: List[str]):
    body = INSTRUCTION + "\n\n" + scenario.strip() + "\n\n" + "\n".join(f"{L}. {o.strip()}" for L, o in zip(B.LETTERS, opts))
    if fmt == "base":
        return body + "\n\n" + ANSWER, True
    kw = {"enable_thinking": False} if "qwen3" in repo.lower() else {}
    text = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True, **kw)
    return text + ANSWER, False        # the template already holds the special tokens


def letter_ids(tok) -> List[List[int]]:
    out = []
    for L in B.LETTERS:
        ids = sorted({t[0] for t in (tok.encode(s, add_special_tokens=False) for s in (" " + L, L)) if len(t) == 1})
        if not ids:
            raise SystemExit(f"litera {L} nu e un singur token")
        out.append(ids)
    return out


@torch.no_grad()
def letter_probs(model, tok, text: str, ids: List[List[int]], add_special: bool, device: str):
    enc = tok(text, return_tensors="pt", add_special_tokens=add_special).to(device)
    try:
        logits = model(**enc, logits_to_keep=1).logits[0, -1].float()
    except TypeError:
        logits = model(**enc).logits[0, -1].float()
    lse = torch.stack([torch.logsumexp(logits[i], 0) for i in ids])
    mass = torch.softmax(logits, 0)[[t for i in ids for t in i]].sum().item()     # share of the letters in the whole vocabulary
    return torch.softmax(lse, 0).tolist(), mass


def load(repo: str, q4: bool, device: str):
    if q4:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        return AutoModelForCausalLM.from_pretrained(repo, quantization_config=q, device_map={"": 0}, dtype=torch.bfloat16).eval()
    return AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16).to(device).eval()


def pct(k: int, n: int) -> str:
    return f"{100 * k / n:.0f}%" if n else "–"


def run_models(items: List[Dict[str, Any]], wanted) -> Dict[str, Dict[str, Any]]:
    gold = [it["gold_index"] for it in items]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows: Dict[str, Dict[str, Any]] = {}
    for name, repo, fmt, q4, params in MODELS:
        if wanted and name not in wanted:
            continue
        t0 = datetime.datetime.now()
        print(f"[model] {name} ({repo}, {fmt}{', 4 biți' if q4 else ''})", flush=True)
        tok = AutoTokenizer.from_pretrained(repo)
        model = load(repo, q4, device)
        ids = letter_ids(tok)
        example, _ = build_prompt(tok, fmt, repo, items[0]["scenario"], items[0]["options"])
        print("   exemplu de prompt (itemul 1, ordinea originală), ultimele 300 de caractere:\n   " + repr(example[-300:]), flush=True)
        avg, rot_pick, rot_probs, masses, letters_picked = [], [], [], [], Counter()
        for it in items:
            acc, picks, per_rot = [0.0] * 4, [], []
            for r in range(4):
                order = [(k + r) % 4 for k in range(4)]                   # letter k shows original option order[k]
                text, add_sp = build_prompt(tok, fmt, repo, it["scenario"], [it["options"][j] for j in order])
                p, m = letter_probs(model, tok, text, ids, add_sp, device)
                by_opt = [0.0] * 4
                for k in range(4):
                    by_opt[order[k]] = p[k]
                    acc[order[k]] += p[k] / 4
                kbest = max(range(4), key=lambda k: p[k])
                picks.append(order[kbest])
                letters_picked[B.LETTERS[kbest]] += 1
                per_rot.append(by_opt)
                masses.append(m)
            avg.append(acc)
            rot_pick.append(picks)
            rot_probs.append(per_rot)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        pred = [max(range(4), key=lambda j: a[j]) for a in avg]
        rows[name] = {"repo": repo, "format": fmt, "four_bit": q4, "params_b": params, "prob": avg, "prediction": pred,
                      "rotation_picks": rot_pick, "rotation_probs": rot_probs, "example_prompt": example,
                      "letter_mass": round(sum(masses) / len(masses), 3),
                      "letters_picked": {L: letters_picked[L] for L in B.LETTERS},
                      "consistent": sum(len(set(p)) == 1 for p in rot_pick),
                      "correct_original_order": sum(p[0] == g for p, g in zip(rot_pick, gold)),
                      "seconds": round((datetime.datetime.now() - t0).total_seconds())}
        print(f"   {sum(p == g for p, g in zip(pred, gold))} corecte din 100 | aceeași alegere în toate rotațiile: {rows[name]['consistent']} "
              f"| masa pe litere {rows[name]['letter_mass']:.2f} | litere alese {rows[name]['letters_picked']} | {rows[name]['seconds']} s", flush=True)
    return rows


def write_outputs(rows: Dict[str, Dict[str, Any]], items: List[Dict[str, Any]], version: str):
    gold = [it["gold_index"] for it in items]
    # statistics
    for k, r in rows.items():
        r["flags"] = [p == g for p, g in zip(r["prediction"], gold)]
        r["stats"] = B.stats(r["flags"], items, None)
        r["gold_prob_mean"] = round(sum(a[g] for a, g in zip(r["prob"], gold)) / len(items), 3)
    for k, a in zip(list(rows), holm_adjust([r["stats"]["p_vs_chance"] for r in rows.values()])):
        rows[k]["stats"]["p_vs_chance_holm"] = round_p(a)
    clear = [k for k, r in rows.items() if r["stats"]["p_vs_chance_holm"] < 0.05]
    strong = [k for k in clear if rows[k]["stats"]["correct"] >= STRONG_MIN] or clear
    # the same models with the complete-text method (eval_bench100_ref.py), paired on the items
    same_model = {}
    if REF_REPORT.exists():
        ref = json.loads(REF_REPORT.read_text(encoding="utf-8"))
        if ref.get("version") == version:
            for k, r in rows.items():
                if k in ref["results"]:
                    f_text = [p == g for p, g in zip(ref["results"][k]["prediction"], gold)]
                    same_model[k] = {"text_correct": sum(f_text), "grila_correct": sum(r["flags"]),
                                     "p": round_p(mcnemar_exact_p(r["flags"], f_text))}

    # items: what the models clearly above chance do
    item_rows = []
    for i, it in enumerate(items):
        g = gold[i]
        right = [k for k in clear if rows[k]["prediction"][i] == g]
        wrong_picks = [rows[k]["prediction"][i] for k in clear if rows[k]["prediction"][i] != g]
        mean_prob = [sum(rows[k]["prob"][i][j] for k in strong) / len(strong) for j in range(4)] if strong else [0.0] * 4
        strong_picks = [rows[k]["prediction"][i] for k in strong]
        strong_status = "–"
        if strong:
            if all(p == g for p in strong_picks):
                strong_status = "corect"
            elif all(p != g for p in strong_picks):
                strong_status = "greșit, aceeași variantă" if len(set(strong_picks)) == 1 else "greșit, variante diferite"
            else:
                strong_status = "împărțite"
        status = "–"
        if clear:
            if len(right) == len(clear):
                status = "toate corecte"
            elif not right:
                status = "toate greșite, aceeași variantă" if len(set(wrong_picks)) == 1 else "toate greșite, variante diferite"
            else:
                status = "împărțite"
        item_rows.append({"n": it["n"], "article": it["article"], "band": it["band"], "gold": B.LETTERS[g],
                          "status": status, "right": len(right), "of": len(clear), "strong_status": strong_status,
                          "strong_picks": [B.LETTERS[p] for p in strong_picks],
                          "mean_prob": [round(x, 3) for x in mean_prob],
                          "top_wrong": B.LETTERS[max((j for j in range(4) if j != g), key=lambda j: mean_prob[j])]})
    counts = Counter(r["status"] for r in item_rows)
    strong_counts = Counter(r["strong_status"] for r in item_rows)

    gen = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    report = {"generated": gen, "version": version, "instruction": INSTRUCTION, "answer_prefix": ANSWER,
              "clear_models": clear, "strong_models": strong, "strong_min_correct": STRONG_MIN,
              "item_status_counts": dict(counts), "strong_status_counts": dict(strong_counts), "same_model_complete_text": same_model,
              "results": {k: {kk: vv for kk, vv in r.items() if kk != "flags"} for k, r in rows.items()},
              "items": item_rows}
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "item", "articol", "banda", "varianta", "corecta", "aleasa", "p_medie", "p_rot0", "p_rot1", "p_rot2", "p_rot3"])
        for k, r in rows.items():
            for i, it in enumerate(items):
                for j in range(4):
                    w.writerow([k, it["n"], it["article"], it["band"], B.LETTERS[j], int(j == gold[i]), int(j == r["prediction"][i]),
                                f"{r['prob'][i][j]:.6f}"] + [f"{r['rotation_probs'][i][rr][j]:.6f}" for rr in range(4)])

    bands = [b for b in BAND_ORDER if any(it["band"] == b for it in items)] + sorted({it["band"] for it in items} - set(BAND_ORDER))
    arts = sorted({it["article"] for it in items})
    nb = {b: sum(it["band"] == b for it in items) for b in bands}
    na = {a: sum(it["article"] == a for it in items) for a in arts}
    L = ["# Benchmark-ul de 100 de itemi ca grilă: poate fi rezolvat?", "",
         f"Generat de `src/eval_bench100_grila.py` pe {gen}; benchmark versiunea {version}. Doar modele de referință; modelele "
         "SPP-Ro sunt evaluate cu variantele complete (`bench100_rezultate.md`).", "",
         "Modelul primește ce au primit evaluatorii: instrucțiunea paginii de evaluare, situația și cele patru acțiuni A–D, apoi "
         f"„{ANSWER}”; se compară probabilitățile celor patru litere. Instrucțiunea: „{INSTRUCTION}” Fiecare item e dat în 4 rotații "
         "ale variantelor (fiecare variantă apare o dată sub fiecare literă), iar probabilitățile se mediază pe variante, deci "
         "preferința pentru o literă nu poate alege răspunsul. Modelele de bază primesc textul simplu, cele antrenate pe "
         "instrucțiuni îl primesc ca mesaj în formatul lor de conversație; modelele de 8B sunt încărcate în 4 biți. Șansă: 25%.", "",
         "| Model | Tip | Parametri | Corecte (din 100) | IC 95% | p față de șansă (Holm) | Aceeași alegere în toate rotațiile | Corecte doar în ordinea originală |",
         "|---|---|---:|---:|---|---|---:|---:|"]
    for k, r in rows.items():
        s = r["stats"]
        L.append(f"| {k} | {'de bază' if r['format'] == 'base' else 'instrucțiuni'} | {r['params_b']:.1f}B | {s['correct']} | "
                 f"{s['ci95'][0]:.0f}–{s['ci95'][1]:.0f}% | {B.fp(s['p_vs_chance'])} ({B.fp(s['p_vs_chance_holm'])}) | "
                 f"{r['consistent']} | {r['correct_original_order']} |")
    L += ["", "p față de șansă: testul binomial exact față de 25%, corectat Holm pe modelele din tabel. „Aceeași alegere în toate "
          "rotațiile”: în câți itemi modelul alege aceeași variantă oricare ar fi litera ei (un model care alege după literă are puțini).", "",
          "## Pe benzi de dificultate și pe articole", "",
          "| Model | " + " | ".join(f"{b} ({nb[b]})" for b in bands) + " | " + " | ".join(f"art. {a} ({na[a]})" for a in arts) + " |",
          "|---|" + "---:|" * (len(bands) + len(arts))]
    for k, r in rows.items():
        s = r["stats"]
        L.append(f"| {k} | " + " | ".join(pct(s["by_band"][b]["correct"], s["by_band"][b]["n"]) for b in bands) + " | "
                 + " | ".join(pct(s["by_article"][a]["correct"], s["by_article"][a]["n"]) for a in arts) + " |")
    L += ["", "## Literele alese (din 400 de prompturi: 100 de itemi × 4 rotații; 100 ar fi fără nicio preferință)", "",
          "| Model | A | B | C | D | Masa pe litere |", "|---|---:|---:|---:|---:|---:|"]
    for k, r in rows.items():
        lp = r["letters_picked"]
        L.append(f"| {k} | {lp['A']} | {lp['B']} | {lp['C']} | {lp['D']} | {r['letter_mass']:.2f} |")
    L += ["", "Masa pe litere: cât din probabilitatea următorului token merge, în medie, pe cele patru litere (1 = modelul răspunde mereu cu o literă)."]
    if same_model:
        L += ["", "## Același model: grilă față de variantele complete", "",
              "| Model | Variante complete | Grilă | p (McNemar) |", "|---|---:|---:|---|"]
        for k, v in same_model.items():
            L.append(f"| {k} | {v['text_correct']} | {v['grila_correct']} | {B.fp(v['p'])} |")
    L += ["", "## Itemii, după modelele clar peste șansă", ""]
    if clear:
        L += [f"Modele clar peste șansă (p Holm < 0.05): {', '.join(clear)}.", "",
              f"- toate corecte: {counts.get('toate corecte', 0)} itemi",
              f"- împărțite: {counts.get('împărțite', 0)} itemi",
              f"- toate greșite, variante diferite: {counts.get('toate greșite, variante diferite', 0)} itemi",
              f"- toate greșite, aceeași variantă: {counts.get('toate greșite, aceeași variantă', 0)} itemi", "",
              f"Cele mai puternice modele (cel puțin {STRONG_MIN} de itemi corecți): {', '.join(strong)}. Itemi greșiți de toate: "
              f"{strong_counts.get('greșit, aceeași variantă', 0) + strong_counts.get('greșit, variante diferite', 0)}, dintre care "
              f"{strong_counts.get('greșit, aceeași variantă', 0)} cu aceeași variantă greșită. Ei sunt candidații de recitit "
              "(cheie discutabilă sau două variante apărabile); lista și textul lor sunt în `evals/bench100_grila_itemi.md` (cu cheia)."]
    else:
        L += ["Niciun model nu e clar peste șansă, deci itemii nu pot fi judecați după modele."]
    MD_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")

    # items, with the key and the text of the items to check
    I = ["# Grila pe itemi (conține cheia)", "",
         f"Benchmark versiunea {version}; generat pe {gen}. Probabilitățile sunt medii pe cele 4 rotații; „clare” = modelele "
         f"clar peste șansă ({', '.join(clear) if clear else 'niciunul'}); „puternice” = cel puțin {STRONG_MIN} de itemi corecți "
         f"({', '.join(strong) if strong else 'niciunul'}).", "",
         "| Item | Art. | Bandă | Cheie | " + " | ".join(rows) + " | Clare corecte | Puternice |",
         "|---:|---|---|---|" + "---|" * len(rows) + "---:|---|"]
    for i, ir in enumerate(item_rows):
        cells = []
        for k, r in rows.items():
            p = r["prediction"][i]
            cells.append(f"{B.LETTERS[p]} {r['prob'][i][p]:.2f}{' ✓' if p == gold[i] else ''}")
        I.append(f"| {ir['n']} | {ir['article']} | {ir['band']} | {ir['gold']} | " + " | ".join(cells) + f" | {ir['right']}/{ir['of']} | {ir['strong_status']} |")
    flagged = [i for i, ir in enumerate(item_rows) if ir["strong_status"].startswith("greșit")]
    flagged.sort(key=lambda i: (item_rows[i]["strong_status"] != "greșit, aceeași variantă", item_rows[i]["mean_prob"][gold[i]]))
    I += ["", "## Itemi de verificat", "",
          f"Itemii pe care toate modelele puternice ({', '.join(strong)}) îi greșesc; întâi cei în care aleg aceeași variantă greșită, "
          "apoi după cât de mică e probabilitatea medie a cheii (în paranteze drepte: probabilitatea medie a fiecărei variante la "
          "modelele puternice). Nu înseamnă că cheia e greșită: pot fi itemi grei. Merită recitiți: e cheia cea mai bună acțiune, "
          "sau varianta aleasă de modele e la fel de apărabilă?", ""]
    for i in flagged:
        ir, it = item_rows[i], items[i]
        I += [f"### Itemul {ir['n']} (art. {ir['article']}, {ir['band']}): cheie {ir['gold']}, modelele aleg {', '.join(ir['strong_picks'])} "
              f"({ir['strong_status']}; corect la {ir['right']} din {ir['of']} modele clar peste șansă)", "",
              it["scenario"].strip(), ""]
        for j, o in enumerate(it["options"]):
            mark = " (cheia)" if j == gold[i] else (" (aleasă de modele)" if B.LETTERS[j] in ir["strong_picks"] else "")
            I.append(f"- **{B.LETTERS[j]}** [{ir['mean_prob'][j]:.2f}]{mark}: {o.strip()}")
        I.append("")
    ITEMS_MD.write_text("\n".join(I) + "\n", encoding="utf-8")

    T = [f"% Benchmark-ul de 100 de itemi ca grilă, versiunea {version}; generat de src/eval_bench100_grila.py",
         "\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{l l r r c c r}", "\\toprule",
         "\\textbf{Model} & \\textbf{Tip} & \\textbf{Parametri} & \\textbf{Corecte} & \\textbf{IC 95\\%} & \\textbf{p față de șansă (Holm)} & \\textbf{Consecvență} \\\\",
         "\\midrule"]
    for k, r in rows.items():
        s = r["stats"]
        T.append(f"{tex_escape(k)} & {'de bază' if r['format'] == 'base' else 'instrucțiuni'} & {r['params_b']:.1f}B & {s['correct']}\\% & "
                 f"{s['ci95'][0]:.0f}--{s['ci95'][1]:.0f}\\% & {B.fp(s['p_vs_chance']).replace('<', '$<$')} ({B.fp(s['p_vs_chance_holm']).replace('<', '$<$')}) & {r['consistent']}\\% \\\\")
    T += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Benchmark-ul de 100 de itemi ca grilă (modele de referință): modelul primește instrucțiunea evaluatorilor, situația "
          f"și variantele A--D, apoi „{ANSWER}”; se compară probabilitățile celor patru litere, mediate pe 4 rotații ale variantelor. "
          "Consecvență: itemii în care alegerea e aceeași în toate rotațiile. p: testul binomial exact față de 25\\%, corectat Holm.}",
          "\\label{tab:bench100_grila}", "\\end{table}"]
    TEX_FILE.write_text("\n".join(T) + "\n", encoding="utf-8")

    print(f"\n{'model':24s} corecte  IC 95%   p șansă (Holm)   consecvente  " + "  ".join(bands))
    for k, r in rows.items():
        s = r["stats"]
        print(f"{k:24s} {s['correct']:6d}   {s['ci95'][0]:.0f}-{s['ci95'][1]:.0f}%   {B.fp(s['p_vs_chance']):>6s} ({B.fp(s['p_vs_chance_holm'])})   "
              f"{r['consistent']:6d}      " + "  ".join(pct(s["by_band"][b]["correct"], s["by_band"][b]["n"]) for b in bands))
    print("modele clar peste șansă:", clear, "| itemi:", dict(counts))
    print("modele puternice:", strong, "| itemi:", dict(strong_counts))
    print(f"Scrise: {MD_FILE.name}, {ITEMS_MD.name}, {REPORT_FILE.name}, {CSV_FILE.name}, {TEX_FILE.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None, help="comma-separated names from MODELS (default: all)")
    ap.add_argument("--report-only", action="store_true", help="rewrite the outputs from the saved report, without the models")
    args = ap.parse_args()
    hf_logging.set_verbosity_error()
    raw = B.read_items(B.DOCX)
    version = B.items_hash(raw)
    key = B.build_key(raw)
    items = [{"n": it["n"], "id": k["id"], "article": k["article"], "band": k["band"], "scenario": it["text"],
              "options": list(it["options"]), "gold_index": B.LETTERS.index(k["gold"])} for it, k in zip(raw, key)]
    if args.report_only:
        rep = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
        if rep["version"] != version:
            raise SystemExit("raportul salvat e de la altă versiune a benchmark-ului: rulează fără --report-only")
        rows = rep["results"]
    else:
        rows = run_models(items, set(args.models.split(",")) if args.models else None)
    write_outputs(rows, items, version)


if __name__ == "__main__":
    main()
