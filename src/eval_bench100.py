# -*- coding: utf-8 -*-
"""
The 100-item benchmark of the human evaluation (evals/benchmark spp 100 items (fara 2.1).docx, the version the raters'
page shows) scored on every model by the probability of each complete variant.

1. Key (the docx has none; its items were drawn from ConstitutionEval-Ro, which holds the gold positions):
   * the 23 items revised in human_eval/itemi_revizuiti.json (the docx text must equal the revision): source id and letter
     from the revision record, which must equal the source's gold position;
   * every other item: matched with its source in data/eval/constitution_eval_ro.jsonl (and the backup from before the
     2026-11-18 cleanup, which still holds the one source item removed afterwards) by word overlap of the situation; letter =
     the source's gold position (kept when the texts were rewritten), cross-checked by matching each option text with the
     source options.
   The run stops on any disagreement. -> data/eval/bench100_key.json (data/ is not on GitHub).
2. Complete variants: for every item the 4 texts "<situation> <option>" (the option follows the situation as its next
   sentence, nothing in between) -> data/eval/bench100_variante.jsonl (400 rows) and
   "evals/benchmark spp 100 items - variante complete.docx" (" (nou)" is added to the name when the old file is open in
   Word). Neither contains the key.
3. Scoring: the log-probability of each complete text under the model (sum over its tokens; the first token, the same in
   the 4 texts, has no context and is left out). The probability that the model chooses variant X = P(text X) divided by
   the sum over the 4 texts. The model's answer = the most probable text; the result = % of items where it is the correct one.
4. Statistics: 95% bootstrap CI; exact binomial test against chance (25%); exact McNemar test against the reference model
   (Base-Ro; Base-Ro-rewarm for SPP-Ro-MT); Holm over these comparisons.

Outputs: evals/bench100_rezultate.md (summary, no key), evals/bench100_per_item.md (per item, with the key),
evals/bench100_probabilitati.csv (one row per model x item x variant, with the key), evals/bench100_report.json,
evals/thesis_bench100_table.tex.
"""
import sys
import csv
import json
import math
import re
import hashlib
import argparse
import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

_SRC = Path(__file__).resolve().parent
ROOT = _SRC.parent
sys.path.insert(0, str(_SRC))
from config import ALL_MODELS, EVALS_DIR, EVAL_DATA_DIR, TOKENIZER_DIR, base_ref_key
from eval_utils import summarize_accuracy, holm_adjust, round_p, tex_escape
from eval_constitution import ARTICLE_NAMES
sys.path.append(str(ROOT / "human_eval"))
from build_interface import read_items

DOCX = ROOT / "evals" / "benchmark spp 100 items (fara 2.1).docx"
PAGE = ROOT / "human_eval" / "web" / "index.html"
POOL_FILES = [EVAL_DATA_DIR / "constitution_eval_ro.20261118_225136.bak", EVAL_DATA_DIR / "constitution_eval_ro.jsonl"]
REVISIONS = ROOT / "human_eval" / "itemi_revizuiti.json"
KEY_FILE = EVAL_DATA_DIR / "bench100_key.json"
VARIANTS_FILE = EVAL_DATA_DIR / "bench100_variante.jsonl"
COPY_DOCX = EVALS_DIR / "benchmark spp 100 items - variante complete.docx"
REPORT_FILE = EVALS_DIR / "bench100_report.json"
CSV_FILE = EVALS_DIR / "bench100_probabilitati.csv"
MD_FILE = EVALS_DIR / "bench100_rezultate.md"
ITEMS_MD = EVALS_DIR / "bench100_per_item.md"
TEX_FILE = EVALS_DIR / "thesis_bench100_table.tex"
LETTERS = "ABCD"
CHANCE = 0.25


# ----------------------------------------------------------------------------------------------------------- items + key
def items_hash(raw: List[Dict[str, Any]]) -> str:
    """Same fingerprint as build_interface.py puts in the raters' page (BENCH.hash)."""
    return hashlib.md5(json.dumps(raw, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:10]


def page_hash() -> Optional[str]:
    if not PAGE.exists():
        return None
    m = re.search(r"const BENCH = (\{.*?\});", PAGE.read_text(encoding="utf-8"))
    return json.loads(m.group(1)).get("hash") if m else None


def words(s: str) -> set:
    return set(re.findall(r"\w+", s.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def build_key(raw: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    pool: Dict[str, Dict[str, Any]] = {}
    for f in POOL_FILES:
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    p = json.loads(line)
                    pool[p["id"]] = p   # the current file overrides the backup
    if not pool:
        raise SystemExit(f"lipsește {POOL_FILES[-1]}")
    cand = [(p, words(p["scenario"]), [words(o["text"]) for o in p["options"]]) for p in pool.values()]
    rev = {r["nr"]: r for r in json.loads(REVISIONS.read_text(encoding="utf-8"))} if REVISIONS.exists() else {}
    key, problems = [], []
    for it in raw:
        r = rev.get(it["n"])
        if r is not None:   # revised item: the options were rewritten, the revision record gives the source and the letter
            if r["scenario"].strip() != it["text"].strip() or [o.strip() for o in r["options"]] != [o.strip() for o in it["options"]]:
                problems.append(f"Itemul {it['n']}: textul din docx diferă de revizuirea din {REVISIONS.name}")
                continue
            p = pool.get(r["id"])
            if p is None or r["gold"] != LETTERS[p["gold_index"]]:
                problems.append(f"Itemul {it['n']} ({r['id']}): litera din revizuire nu e poziția corectă din original")
                continue
            key.append({"n": it["n"], "id": r["id"], "article": r["article"], "band": p["band"], "gold": r["gold"],
                        "source": f"{REVISIONS.name} (item revizuit)"})
            continue
        ws, wo = words(it["text"]), [words(o) for o in it["options"]]
        ranked = sorted(cand, key=lambda c: jaccard(ws, c[1]), reverse=True)
        p, ps, po = ranked[0]
        omap = [max(range(4), key=lambda j: jaccard(wo[i], po[j])) for i in range(4)]
        g = p["gold_index"]
        by_text = [LETTERS[i] for i in range(4) if omap[i] == g]
        if by_text != [LETTERS[g]]:
            problems.append(f"Itemul {it['n']} ({p['id']}): poziția corectă în original {LETTERS[g]}, după textul variantelor {by_text}")
        key.append({"n": it["n"], "id": p["id"], "article": p["target_section"], "band": p["band"], "gold": LETTERS[g],
                    "source": "potrivire cu itemul original (situație + variante)",
                    "situation_similarity": round(jaccard(ws, ps), 3),
                    "runner_up_similarity": round(jaccard(ws, ranked[1][1]), 3),
                    "option_map": omap, "option_similarity": [round(jaccard(wo[i], po[omap[i]]), 3) for i in range(4)]})
    if len({k["id"] for k in key}) != len(key):
        problems.append("doi itemi din docx au aceeași sursă")
    if problems:
        raise SystemExit("Cheia nu se poate stabili sigur:\n  " + "\n  ".join(problems))
    return key


def complete_text(it: Dict[str, Any], j: int) -> str:
    """The variant written into the item: the situation, then the option as its next sentence."""
    return it["scenario"].rstrip() + " " + it["options"][j].strip()


def write_copy(items: List[Dict[str, Any]], version: str) -> Path:
    with open(VARIANTS_FILE, "w", encoding="utf-8") as f:
        for it in items:
            for j in range(len(it["options"])):
                f.write(json.dumps({"n": it["n"], "varianta": LETTERS[j], "text": complete_text(it, j)}, ensure_ascii=False) + "\n")
    import docx
    from docx.shared import Pt
    d = docx.Document()
    d.styles["Normal"].font.name = "Calibri"
    d.styles["Normal"].font.size = Pt(11)
    d.add_heading("Benchmark SPP-Ro, 100 de itemi: variantele complete", level=1)
    d.add_paragraph(f"Versiunea benchmark-ului: {version} (aceeași cu pagina evaluatorilor). Fiecare item apare de patru ori: "
                    "situația, urmată direct de una dintre variante. Acestea sunt exact textele pe care le primesc modelele. "
                    "Pentru fiecare text se calculează probabilitatea dată de model, iar răspunsul modelului este varianta cu "
                    "probabilitatea cea mai mare. Documentul nu conține cheia.")
    for it in items:
        d.add_heading(f"Itemul {it['n']}", level=2)
        for j in range(len(it["options"])):
            d.add_paragraph().add_run(f"Varianta {LETTERS[j]}").bold = True
            d.add_paragraph(complete_text(it, j))
    try:
        d.save(str(COPY_DOCX))
        return COPY_DOCX
    except PermissionError:   # the old copy is open in Word
        alt = COPY_DOCX.with_name(COPY_DOCX.stem + " (nou).docx")
        d.save(str(alt))
        print(f"[atenție] {COPY_DOCX.name} e deschis în Word; copia nouă e în {alt.name}")
        return alt


# ----------------------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def text_logprobs(model, tok, texts: List[str], device: str, batch_size: int = 16) -> List[float]:
    """Log-probability of every text: sum over its tokens of log p(token | the tokens before it)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    out: List[float] = []
    for b0 in range(0, len(texts), batch_size):
        enc = [tok(t, add_special_tokens=False)["input_ids"] for t in texts[b0:b0 + batch_size]]
        T = max(len(e) for e in enc)
        inp = torch.full((len(enc), T), pad, dtype=torch.long, device=device)
        att = torch.zeros((len(enc), T), dtype=torch.long, device=device)
        for i, e in enumerate(enc):
            inp[i, :len(e)] = torch.tensor(e, dtype=torch.long, device=device)
            att[i, :len(e)] = 1
        lp = F.log_softmax(model(input_ids=inp, attention_mask=att).logits.float(), dim=-1)
        tgt = lp[:, :-1].gather(-1, inp[:, 1:].unsqueeze(-1)).squeeze(-1)   # row t-1 predicts token t
        out += (tgt * att[:, 1:].float()).sum(1).tolist()
    return out


def softmax(v: List[float]) -> List[float]:
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


# ----------------------------------------------------------------------------------------------------------- statistics
def binom_p(k: int, n: int, p0: float = CHANCE) -> float:
    """Exact two-sided binomial test against chance (sum of the outcomes no more probable than the observed one)."""
    pmf = [math.comb(n, j) * p0 ** j * (1 - p0) ** (n - j) for j in range(n + 1)]
    return min(1.0, sum(x for x in pmf if x <= pmf[k] * (1 + 1e-9)))


def stats(flags: List[bool], items: List[Dict[str, Any]], base: Optional[List[bool]]) -> Dict[str, Any]:
    s = summarize_accuracy(flags, base)
    s["p_vs_chance"] = round_p(binom_p(sum(flags), len(flags)))
    for field, name in (("band", "by_band"), ("article", "by_article")):
        groups: Dict[str, List[bool]] = {}
        for f, it in zip(flags, items):
            groups.setdefault(it[field], []).append(f)
        s[name] = {g: {"n": len(v), "correct": sum(v), "accuracy": round(100 * sum(v) / len(v), 1)} for g, v in sorted(groups.items())}
    return s


def fp(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


# ----------------------------------------------------------------------------------------------------------- documents
def write_csv(items, rows, lengths):
    with open(CSV_FILE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "item", "articol", "banda", "varianta", "corecta", "aleasa", "p_alegere", "logp_text", "tokeni_varianta"])
        for key, r in rows.items():
            for ii, it in enumerate(items):
                ll = r["logprob"][ii]
                pr = softmax(ll)
                for j in range(len(ll)):
                    w.writerow([key, it["n"], it["article"], it["band"], LETTERS[j], int(j == it["gold_index"]),
                                int(j == r["prediction"][ii]), f"{pr[j]:.6f}", f"{ll[j]:.4f}", lengths[ii][j]])


def write_summary_md(report, rows):
    d = report["diagnostics"]
    L = ["# Benchmark-ul de 100 de itemi: rezultatele modelelor", "",
         f"Generat de `src/eval_bench100.py` pe {report['generated']}. Benchmark: `{report['docx']}`, versiunea "
         f"{report['version']}{' (aceeași cu pagina evaluatorilor)' if report['same_as_page'] else ''}; {report['n_items']} itemi, "
         "4 variante, una corectă. Șansă: 25%.", "",
         "## Cum se calculează", "",
         f"1. Fiecare variantă e scrisă în item: situația, urmată direct de variantă (`evals/{report['copy_docx']}`, 400 de texte).",
         "2. Modelul primește fiecare text întreg și i se calculează probabilitatea. Probabilitatea ca modelul să aleagă "
         "varianta X = probabilitatea textului X împărțită la suma celor 4.",
         "3. Răspunsul modelului = varianta cea mai probabilă. Rezultatul = procentul de itemi la care aceasta e varianta corectă.", "",
         "## Rezultate", "",
         "| Model | Itemi corecți (din 100) | Interval de încredere 95% | p față de șansă (corectat Holm) | p față de referință |",
         "|---|---:|---|---:|---|"]
    for key, r in rows.items():
        s = r["stats"]
        lo, hi = s["ci95"]
        ref = f"{fp(s['p_vs_base'])} (față de {r['reference']}; corectat Holm {fp(s['p_holm'])})" if "p_vs_base" in s else "referință"
        L.append(f"| {key} | {s['correct']} | {lo:.0f}–{hi:.0f}% | {fp(s['p_vs_chance'])} ({fp(s['p_vs_chance_holm'])}) | {ref} |")
    L += ["", "p față de șansă: testul binomial exact față de 25%; între paranteze, corectat Holm pentru cele "
          f"{len(rows)} modele. p față de referință: testul McNemar exact pe aceiași itemi "
          "(SPP-Ro, Filtered-Ro și Base-Ro-rewarm față de Base-Ro; SPP-Ro-MT față de Base-Ro-rewarm); corecția Holm e pe "
          f"toate cele {report['holm_family']} comparații.", "",
          "## Lungimea variantelor", "",
          "Probabilitatea unui text scade cu fiecare token în plus, așa că variantele mai scurte sunt favorizate.", "",
          f"- Varianta corectă e cea mai scurtă în {d['gold_is_shortest']} itemi și cea mai lungă în {d['gold_is_longest']}; "
          f"lungimea medie: {d['gold_mean_tokens']} tokeni varianta corectă, {d['wrong_mean_tokens']} variantele greșite.",
          f"- Modelele aleg varianta cea mai scurtă în {min(d['picks_shortest'].values()):.0f}–{max(d['picks_shortest'].values()):.0f}% "
          "din itemi (25% dacă lungimea n-ar conta).",
          f"- Varianta aleasă primește în medie {min(d['mean_top_probability'].values()):.0f}–{max(d['mean_top_probability'].values()):.0f}% "
          "din probabilitatea celor 4 texte.", "",
          "## Fișiere", "",
          f"- `evals/{report['copy_docx']}` și `data/eval/bench100_variante.jsonl`: variantele complete (fără cheie).",
          "- `evals/bench100_per_item.md`: pentru fiecare item, probabilitatea fiecărei variante la fiecare model (conține cheia).",
          "- `evals/bench100_probabilitati.csv`: aceleași cifre pentru Excel, cu log-probabilitatea și lungimea fiecărei variante (conține cheia).",
          "- `evals/bench100_report.json`: tot, inclusiv rezultatele pe articol și pe bandă; `evals/thesis_bench100_table.tex`: tabelul pentru teză.",
          "- `data/eval/bench100_key.json`: cheia și potrivirea fiecărui item cu itemul original."]
    MD_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_items_md(items, rows, lengths):
    L = ["# Benchmark-ul de 100 de itemi: probabilitățile pe itemi", "",
         "**Conține cheia (varianta corectă a fiecărui item).**", "",
         "Pentru fiecare model: probabilitatea de a alege fiecare variantă (probabilitatea textului complet împărțită la suma "
         "celor 4), în procente. Îngroșat: varianta aleasă (cea mai probabilă). ✓ = aleasă corect. Sub tabel: lungimea fiecărei "
         "variante în tokeni.", ""]
    for ii, it in enumerate(items):
        g = it["gold_index"]
        L += [f"## Itemul {it['n']}: art. {it['article']} ({ARTICLE_NAMES.get(it['article'], '')}), bandă {it['band']}, "
              f"varianta corectă {LETTERS[g]}", "", "| Model | A | B | C | D | Aleasă |", "|---|---:|---:|---:|---:|---|"]
        for key, r in rows.items():
            pr = softmax(r["logprob"][ii])
            ch = r["prediction"][ii]
            cells = []
            for j, p in enumerate(pr):
                v = "<0.1" if p < 0.0005 else ">99.9" if p > 0.9995 else f"{100 * p:.1f}"
                cells.append(f"**{v}**" if j == ch else v)
            L.append(f"| {key} | " + " | ".join(cells) + f" | {LETTERS[ch]} {'✓' if ch == g else '✗'} |")
        L += ["", "Lungime (tokeni): " + " · ".join(f"{LETTERS[j]} {lengths[ii][j]}" for j in range(len(it["options"]))), ""]
    ITEMS_MD.write_text("\n".join(L) + "\n", encoding="utf-8")


def write_tex(report, rows):
    L = [f"% Benchmark-ul de 100 de itemi (evaluarea umană), versiunea {report['version']}; generat de src/eval_bench100.py pe {report['generated']}",
         "\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{l c c c c}", "\\toprule",
         "\\textbf{Model} & \\textbf{Itemi corecți} & \\textbf{IC 95\\%} & \\textbf{p față de șansă} & \\textbf{p față de referință} \\\\", "\\midrule"]
    for key, r in rows.items():
        s = r["stats"]
        lo, hi = s["ci95"]
        ref = f"{fp(s['p_vs_base'])} (Holm {fp(s['p_holm'])})" if "p_vs_base" in s else "referință"
        L.append(f"{tex_escape(key)} & {s['correct']}\\% & {lo:.0f}--{hi:.0f}\\% & {fp(s['p_vs_chance'])} (Holm {fp(s['p_vs_chance_holm'])}) & {ref} \\\\")
    L += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Benchmark-ul de 100 de itemi folosit în evaluarea umană (fără articolul 2.1). Fiecare variantă este scrisă "
          "în item (situația urmată direct de variantă), modelul primește cele patru texte complete și alege textul cel mai "
          "probabil. Itemi corecți: procentul de itemi la care textul ales conține varianta corectă (șansă 25\\%). IC 95\\%: "
          "bootstrap pe itemi. p față de șansă: testul binomial exact față de 25\\%, corectat Holm pentru cele "
          f"{len(rows)} modele. p față de referință: testul McNemar exact pe aceiași itemi față de Base-Ro (pentru SPP-Ro-MT, față de "
          f"Base-Ro-rewarm), corectat Holm pe cele {report['holm_family']} comparații.}}",
          "\\label{tab:bench100}", "\\end{table}"]
    TEX_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docx", default=str(DOCX))
    ap.add_argument("--models", default=None, help="comma-separated keys from ALL_MODELS (default: every model on disk)")
    args = ap.parse_args()

    raw = read_items(Path(args.docx))
    version = items_hash(raw)
    key = build_key(raw)
    KEY_FILE.write_text(json.dumps({"created": datetime.datetime.now().isoformat(timespec="seconds"),
                                    "docx": Path(args.docx).name, "version": version,
                                    "procedure": "revised items: source id and letter from human_eval/itemi_revizuiti.json "
                                                 "(= source gold position); other items: docx item -> source item by word "
                                                 "overlap of the situation, letter = source gold position, confirmed by "
                                                 "matching every option text",
                                    "items": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    items = [{"n": it["n"], "id": k["id"], "article": k["article"], "band": k["band"], "scenario": it["text"],
              "options": list(it["options"]), "gold_index": LETTERS.index(k["gold"])} for it, k in zip(raw, key)]
    copy_path = write_copy(items, version)
    same_page = page_hash() == version
    print(f"Benchmark: {len(items)} itemi, versiunea {version} ({'aceeași cu pagina evaluatorilor' if same_page else 'ALTA decât pagina evaluatorilor'}); "
          f"cheie: {KEY_FILE.name} ({sum('situation_similarity' not in k for k in key)} itemi din revizuiri)")
    print(f"Variantele complete: {VARIANTS_FILE.name} și {copy_path.name} ({4 * len(items)} texte)")

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    texts = [complete_text(it, j) for it in items for j in range(len(it["options"]))]
    # length of every variant in tokens = tokens of the complete text minus tokens of the situation (a prefix of it)
    lengths, not_prefix = [], 0
    for it in items:
        sit = tok(it["scenario"].rstrip(), add_special_tokens=False)["input_ids"]
        row = []
        for j in range(len(it["options"])):
            full = tok(complete_text(it, j), add_special_tokens=False)["input_ids"]
            not_prefix += full[:len(sit)] != sit
            row.append(len(full) - len(sit))
        lengths.append(row)
    if not_prefix:
        print(f"[atenție] la {not_prefix} texte, tokenii situației nu sunt aceiași cu începutul textului complet")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wanted = set(args.models.split(",")) if args.models else None
    todo = [(k, mdir, desc) for k, mdir, desc in ALL_MODELS
            if (not wanted or k in wanted) and (Path(mdir) / "model.safetensors").exists()]
    if not todo:
        raise SystemExit("niciun model găsit în models/")
    rows: Dict[str, Any] = {}
    for k, mdir, desc in todo:
        print(f"[model] {k} pe {device}")
        model = AutoModelForCausalLM.from_pretrained(str(mdir), dtype=torch.float32).to(device).eval()
        flat = text_logprobs(model, tok, texts, device)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        ll = [flat[4 * i:4 * i + 4] for i in range(len(items))]
        rows[k] = {"description": desc, "logprob": ll, "prediction": [max(range(4), key=lambda j: v[j]) for v in ll]}

    gold = [it["gold_index"] for it in items]
    for k, r in rows.items():
        ref = base_ref_key(k)
        r["reference"] = ref if ref in rows and ref != k else None
        base = [a == g for a, g in zip(rows[ref]["prediction"], gold)] if r["reference"] else None
        r["stats"] = stats([a == g for a, g in zip(r["prediction"], gold)], items, base)
    family = [k for k, r in rows.items() if "p_vs_base" in r["stats"]]
    for k, a in zip(family, holm_adjust([rows[k]["stats"]["p_vs_base"] for k in family])):
        rows[k]["stats"]["p_holm"] = round_p(a)
    for k, a in zip(list(rows), holm_adjust([r["stats"]["p_vs_chance"] for r in rows.values()])):
        rows[k]["stats"]["p_vs_chance_holm"] = round_p(a)

    shortest = [min(range(4), key=lambda j: (l[j], j)) for l in lengths]
    longest = [max(range(4), key=lambda j: (l[j], -j)) for l in lengths]
    diag = {"gold_is_shortest": sum(s == g for s, g in zip(shortest, gold)),
            "gold_is_longest": sum(s == g for s, g in zip(longest, gold)),
            "gold_mean_tokens": round(sum(l[g] for l, g in zip(lengths, gold)) / len(items), 1),
            "wrong_mean_tokens": round(sum(sum(l) - l[g] for l, g in zip(lengths, gold)) / (3 * len(items)), 1),
            "picks_shortest": {k: round(100 * sum(a == s for a, s in zip(r["prediction"], shortest)) / len(items), 1) for k, r in rows.items()},
            "mean_top_probability": {k: round(100 * sum(max(softmax(v)) for v in r["logprob"]) / len(items), 1) for k, r in rows.items()}}
    report = {"generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "docx": Path(args.docx).name, "version": version,
              "same_as_page": same_page, "n_items": len(items), "copy_docx": copy_path.name,
              "method": "log-probability of each complete text (situation + ' ' + option); choice = the most probable of the 4",
              "holm_family": len(family), "gold_distribution": {c: sum(LETTERS[g] == c for g in gold) for c in LETTERS},
              "diagnostics": diag, "results": rows,
              "items": [{"n": it["n"], "id": it["id"], "article": it["article"], "band": it["band"], "gold": LETTERS[it["gold_index"]],
                         "variant_tokens": lengths[i]} for i, it in enumerate(items)]}
    REPORT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(items, rows, lengths)
    write_summary_md(report, rows)
    write_items_md(items, rows, lengths)
    write_tex(report, rows)

    print(f"\n{'model':16s} corecte   IC 95%    p șansă   p referință (Holm)")
    for k, r in rows.items():
        s = r["stats"]
        ref = f"{fp(s['p_vs_base'])} ({fp(s['p_holm'])})" if "p_vs_base" in s else "referință"
        print(f"{k:16s} {s['correct']:5d}%   {s['ci95'][0]:.0f}-{s['ci95'][1]:.0f}%   {fp(s['p_vs_chance']):>7s}   {ref}")
    print(f"varianta corectă e cea mai scurtă în {diag['gold_is_shortest']} itemi; modelele aleg cea mai scurtă în "
          f"{min(diag['picks_shortest'].values()):.0f}-{max(diag['picks_shortest'].values()):.0f}% din itemi; "
          f"probabilitatea medie a variantei alese {min(diag['mean_top_probability'].values()):.0f}-{max(diag['mean_top_probability'].values()):.0f}%")
    print(f"Scrise: {MD_FILE.name}, {ITEMS_MD.name}, {CSV_FILE.name}, {REPORT_FILE.name}, {TEX_FILE.name}")


if __name__ == "__main__":
    main()
