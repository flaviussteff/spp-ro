# -*- coding: utf-8 -*-
"""
Deliberative mode (secondary analysis, fixed before scoring): the SPP models read through the <assistant> marker, on
the 100-item benchmark (4 complete variants per item) and on its 100 minimal pairs.

Why: SPP training puts <assistant> + a reflection inside 10% of the documents. The text after a reflection cannot see
it, and its positions continue as if the reflection were absent, so plain text is modelled as in Base-Ro (checked by
test_packing.py). The scores of eval_bench100.py and eval_bench100_pairs.py, which have no marker, therefore read the
part of the model that SPP leaves unchanged; what SPP adds is reached only after the marker.

Texts, as in training (spp_collator.encode_item) and as in the deliberative rows of eval_constitution.py: the tokens of
the situation (trailing whitespace removed), the <assistant> token, then the tokens of the variant (or of the pair's
sentence) encoded on their own, with no space in between. The variant takes the place of a reflection.
Score = sum of the log-probabilities of the variant's tokens. The situation and the marker are the same for every
variant of an item, so the choice equals the choice made on the whole text. Choice = the most probable variant.

Rows: SPP-Ro and SPP-Ro-MT with the marker. Each is compared on the same items (exact McNemar test) with:
  (a) its reference model without the marker (Base-Ro; Base-Ro-rewarm for SPP-Ro-MT), as in the main tables;
  (b) the same model without the marker (the effect of the marker).
Holm is applied over these 8 comparisons (2 benchmarks x 2 models x 2 comparisons). The exact binomial test against
chance (25% for the items, 50% for the pairs) is corrected with Holm over the 4 rows.

The scores without the marker are read from the main results (evals/bench100_report.json and
data/eval/bench100_perechi_scoruri.json), which must be for the same benchmark version and pairs. For both SPP models
they are also recomputed here and compared with the saved ones, to check that the models and texts are the same.
Descriptive only: the mean log-probability per token of the variants with and without the marker (how much the variants
look like what the model expects after the marker), how often the choice changes, and how often the shortest variant is
chosen.

Outputs: evals/bench100_deliberativ_rezultate.md and evals/thesis_bench100_delib_table.tex (no key, no texts);
data/eval/bench100_deliberativ_scoruri.json (per item and pair; data/ is not on GitHub).

  python src/eval_bench100_delib.py
"""
import sys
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
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils import logging as hf_logging

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC))
import eval_bench100 as B
import eval_bench100_pairs as P
from config import ALL_MODELS, EVAL_DATA_DIR, TOKENIZER_DIR, base_ref_key
from eval_utils import mcnemar_exact_p, holm_adjust, round_p

MARKER = "<assistant>"
DELIB_MODELS = ["SPP-Ro", "SPP-Ro-MT"]
REFLECTION_BUDGET = 128          # spp_collator: a reflection is cut at 128 tokens
SCORES_FILE = EVAL_DATA_DIR / "bench100_deliberativ_scoruri.json"
MD_FILE = B.EVALS_DIR / "bench100_deliberativ_rezultate.md"
TEX_FILE = B.EVALS_DIR / "thesis_bench100_delib_table.tex"
BENCH_NAME = {"items": "100 de itemi (4 variante)", "pairs": "perechile minime"}
BENCH_TEX = {"items": "100 itemi", "pairs": "perechi"}


@torch.no_grad()
def continuation_logprobs(model, prefixes: List[List[int]], conts: List[List[int]], device: str,
                          batch_size: int = 16) -> List[float]:
    """Sum of log p(token | everything before it) over the continuation tokens, for every (prefix, continuation)."""
    out: List[float] = []
    for b0 in range(0, len(conts), batch_size):
        pre, con = prefixes[b0:b0 + batch_size], conts[b0:b0 + batch_size]
        seqs = [p + c for p, c in zip(pre, con)]
        T = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
        att = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            inp[i, :len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            att[i, :len(s)] = 1
        lp = F.log_softmax(model(input_ids=inp, attention_mask=att).logits.float(), dim=-1)
        for i, (p, c) in enumerate(zip(pre, con)):
            rows = lp[i, len(p) - 1:len(p) + len(c) - 1]          # row t-1 predicts token t
            tgt = torch.tensor(c, dtype=torch.long, device=device)
            out.append(rows.gather(-1, tgt.unsqueeze(-1)).sum().item())
    return out


def acc(flags: List[bool]) -> float:
    return round(100 * sum(flags) / len(flags), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    hf_logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR))
    mid = tok.convert_tokens_to_ids(MARKER)
    if not isinstance(mid, int) or mid == tok.unk_token_id or tok.convert_ids_to_tokens(mid) != MARKER:
        raise SystemExit(f"tokenul {MARKER} nu există în tokenizer")

    def enc(s: str) -> List[int]:
        return tok(s, add_special_tokens=False)["input_ids"]

    # the 100 items: texts from the docx, key and scores without the marker from eval_bench100.py
    raw = B.read_items(B.DOCX)
    version = B.items_hash(raw)
    rep = json.loads(B.REPORT_FILE.read_text(encoding="utf-8"))
    if rep.get("version") != version:
        raise SystemExit(f"{B.REPORT_FILE.name} e pentru altă versiune a benchmark-ului: rulează întâi src/eval_bench100.py")
    if [it["n"] for it in raw] != [it["n"] for it in rep["items"]]:
        raise SystemExit(f"ordinea itemilor din {B.REPORT_FILE.name} diferă de docx")
    items = [{"n": it["n"], "article": k["article"], "band": k["band"], "scenario": it["text"],
              "options": list(it["options"]), "gold_index": B.LETTERS.index(k["gold"])} for it, k in zip(raw, rep["items"])]
    gold = [it["gold_index"] for it in items]

    # the minimal pairs and their scores without the marker from eval_bench100_pairs.py
    pairs, pversion, phash = P.load_pairs()
    psaved = json.loads(P.SCORES_FILE.read_text(encoding="utf-8")) if P.SCORES_FILE.exists() else {}
    if psaved.get("pairs_hash") != phash or psaved.get("items") != [p["n"] for p in pairs]:
        raise SystemExit(f"{P.SCORES_FILE.name} nu e pentru perechile {phash}: rulează întâi src/eval_bench100_pairs.py --set ours")

    need = list(dict.fromkeys(DELIB_MODELS + [base_ref_key(k) for k in DELIB_MODELS]))
    miss = [k for k in need if k not in rep["results"] or k not in psaved["models"]]
    if miss:
        raise SystemExit(f"lipsesc scorurile fără marcaj pentru {miss}")
    plain_pred = {k: rep["results"][k]["prediction"] for k in need}
    plain_items = {k: [p == g for p, g in zip(plain_pred[k], gold)] for k in need}
    plain_pairs = {k: [lc > lg for lc, lg in psaved["models"][k]["logprob"]] for k in need}

    # token lists, as in training: situation (no trailing whitespace) + marker, then the variant encoded on its own
    sit = {"items": [enc(it["scenario"].rstrip()) for it in items], "pairs": [enc(p["scenario"].rstrip()) for p in pairs]}
    var_text = {"items": [[o.strip() for o in it["options"]] for it in items],
                "pairs": [[p[k].strip() for k in ("corect", "gresit")] for p in pairs]}
    var = {b: [[enc(t) for t in row] for row in var_text[b]] for b in var_text}
    all_vars = [v for b in var for row in var[b] for v in row]
    longest, over = max(len(v) for v in all_vars), sum(len(v) > REFLECTION_BUDGET for v in all_vars)
    # the same variants without the marker: the tokens of the complete text that follow the situation's tokens
    plain_cont, not_prefix = {}, 0
    for b in var_text:
        rows = []
        for s, scen, row in zip(sit[b], (it["scenario"] for it in (items if b == "items" else pairs)), var_text[b]):
            r = []
            for t in row:
                full = enc(scen.rstrip() + " " + t)
                not_prefix += full[:len(s)] != s
                r.append(full[len(s):])
            rows.append(r)
        plain_cont[b] = rows
    print(f"Benchmark {version}, perechi {phash}; tokenul {MARKER} = {mid}; variante: cel mult {longest} tokeni "
          f"({over} peste limita de {REFLECTION_BUDGET} a reflecțiilor); texte la care situația nu e prefix: {not_prefix}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdirs = {k: d for k, d, _ in ALL_MODELS}
    scores: Dict[str, Dict[str, Any]] = {}
    check: Dict[str, Any] = {}
    per_token: Dict[str, Dict[str, Any]] = {}
    for k in DELIB_MODELS:
        t0 = datetime.datetime.now()
        print(f"[model] {k} pe {device}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(str(mdirs[k]), dtype=torch.float32).to(device).eval()
        scores[k], per_token[k] = {}, {}
        for b in ("items", "pairs"):
            pre = [s + [mid] for s, row in zip(sit[b], var[b]) for _ in row]
            con = [v for row in var[b] for v in row]
            flat = continuation_logprobs(model, pre, con, device)
            w = len(var[b][0])
            scores[k][b] = [flat[i:i + w] for i in range(0, len(flat), w)]
            # without the marker, on the variant tokens only (descriptive: log-probability per token)
            pre0 = [s for s, row in zip(sit[b], plain_cont[b]) for _ in row]
            con0 = [c for row in plain_cont[b] for c in row]
            flat0 = continuation_logprobs(model, pre0, con0, device)
            per_token[k][b] = {"with_marker": round(sum(flat) / sum(len(c) for c in con), 3),
                               "without_marker": round(sum(flat0) / sum(len(c) for c in con0), 3)}
        # check: the complete texts without the marker, scored as in the main tables, give the saved scores
        re_i = B.text_logprobs(model, tok, [B.complete_text(it, j) for it in items for j in range(len(it["options"]))], device)
        re_p = B.text_logprobs(model, tok, P.texts_of(pairs), device)
        sv_i = [x for row in rep["results"][k]["logprob"] for x in row]
        sv_p = [x for row in psaved["models"][k]["logprob"] for x in row]
        pred_i = [max(range(4), key=lambda j: re_i[4 * i + j]) for i in range(len(items))]
        flags_p = [re_p[2 * i] > re_p[2 * i + 1] for i in range(len(pairs))]
        check[k] = {"items_max_abs_diff": round(max(abs(a - b) for a, b in zip(re_i, sv_i)), 5),
                    "pairs_max_abs_diff": round(max(abs(a - b) for a, b in zip(re_p, sv_p)), 5),
                    "same_choices": pred_i == plain_pred[k] and flags_p == plain_pairs[k]}
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"   gata în {round((datetime.datetime.now() - t0).total_seconds())} s; verificare fără marcaj: "
              f"diferență maximă {check[k]['items_max_abs_diff']} / {check[k]['pairs_max_abs_diff']}, "
              f"aceleași alegeri: {'da' if check[k]['same_choices'] else 'NU'}", flush=True)
    if not all(c["same_choices"] for c in check.values()):
        raise SystemExit("scorurile fără marcaj recalculate nu dau aceleași alegeri ca cele salvate: nu scriu rezultatele")

    # statistics
    rows: List[Dict[str, Any]] = []
    for b in ("items", "pairs"):
        for k in DELIB_MODELS:
            ref = base_ref_key(k)
            ll = scores[k][b]
            lens = [[len(v) for v in row] for row in var[b]]
            if b == "items":
                pred = [max(range(len(v)), key=lambda j: v[j]) for v in ll]
                flags = [p == g for p, g in zip(pred, gold)]
                s = B.stats(flags, items, plain_items[ref])
                s["p_correct_mean"] = round(100 * sum(B.softmax(v)[g] for v, g in zip(ll, gold)) / len(ll), 1)
                shortest = [min(range(len(l)), key=lambda j: (l[j], j)) for l in lens]
                s["picks_shortest"] = round(100 * sum(p == q for p, q in zip(pred, shortest)) / len(pred), 1)
                s["picks_shortest_without_marker"] = rep["diagnostics"]["picks_shortest"].get(k)
                s["choice_changed"] = sum(p != q for p, q in zip(pred, plain_pred[k]))
                same = plain_items[k]
                art_plain = {a: acc([f for f, it in zip(same, items) if it["article"] == a]) for a in s["by_article"]}
                s["by_article"] = {a: {"n": v["n"], "with_marker": v["accuracy"], "without_marker": art_plain[a]}
                                   for a, v in s["by_article"].items()}
            else:
                s = P.model_stats({"logprob": ll, "tokens": lens}, pairs, plain_pairs[ref])
                flags = [lc > lg for lc, lg in ll]
                same = plain_pairs[k]
                s["choice_changed"] = sum(a != c for a, c in zip(flags, same))
                s["by_article"] = {a: {"n": sum(p["article"] == a for p in pairs), "with_marker": v,
                                       "without_marker": acc([f for f, p in zip(same, pairs) if p["article"] == a])}
                                   for a, v in s["by_article"].items()}
            s["accuracy_without_marker"] = acc(same)
            s["reference_accuracy"] = acc(plain_items[ref] if b == "items" else plain_pairs[ref])
            s["p_vs_same"] = round_p(mcnemar_exact_p(flags, same))
            s["gained_vs_same"] = sum(a and not c for a, c in zip(flags, same))
            s["lost_vs_same"] = sum(c and not a for a, c in zip(flags, same))
            s["logprob_per_token"] = per_token[k][b]
            rows.append({"bench": b, "model": k, "reference": ref, "stats": s, "logprob": ll})
    fam = [(i, f) for i in range(len(rows)) for f in ("p_vs_base", "p_vs_same")]
    for (i, f), a in zip(fam, holm_adjust([rows[i]["stats"][f] for i, f in fam])):
        rows[i]["stats"][f + "_holm"] = round_p(a)
    for r, a in zip(rows, holm_adjust([r["stats"]["p_vs_chance"] for r in rows])):
        r["stats"]["p_vs_chance_holm"] = round_p(a)

    gen = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    SCORES_FILE.write_text(json.dumps({
        "generated": gen, "benchmark_version": version, "pairs_hash": phash, "marker": MARKER, "marker_id": mid,
        "design": "situation.rstrip() tokens + [<assistant>] + variant tokens encoded alone; score = sum log p of the "
                  "variant tokens; SPP-Ro vs Base-Ro and SPP-Ro-MT vs Base-Ro-rewarm without the marker, and each vs "
                  "itself without the marker (exact McNemar, Holm over 8); binomial vs chance (Holm over 4)",
        "longest_variant_tokens": longest, "variants_over_budget": over, "situation_not_prefix": not_prefix,
        "check_without_marker": check, "items": [it["n"] for it in items], "pairs": [p["n"] for p in pairs],
        "rows": rows}, ensure_ascii=False), encoding="utf-8")

    # report without the key and without texts
    def pv(s, f):
        return f"{B.fp(s[f])} ({B.fp(s[f + '_holm'])})"
    L = ["# Modul deliberativ (`<assistant>`) pe benchmark-ul de 100 de itemi și pe perechile minime", "",
         f"Generat de `src/eval_bench100_delib.py` pe {gen}; benchmark versiunea {version}; perechile {phash}.", "",
         "Antrenarea SPP pune într-un document `<assistant>` urmat de o reflecție, iar textul de după reflecție nu o vede. "
         "De aceea, fără marcaj, SPP-Ro citește textul ca Base-Ro, iar ce a învățat în plus apare doar după `<assistant>`. "
         "Aici, după situație urmează direct tokenul `<assistant>`, apoi varianta (sau fraza din pereche), exact cum urmează "
         "reflecția la antrenare. Se compară probabilitatea variantelor în acest loc, iar modelul alege varianta cea mai "
         "probabilă. Analiză secundară, stabilită înainte de rulare; tabelele principale nu se schimbă.", "",
         "## Rezultate", "",
         "| Test | Model | Fără marcaj | Cu `<assistant>` | IC 95% | p față de șansă (Holm) | Față de referința fără marcaj: câștigate / pierdute, p (Holm) | Față de același model fără marcaj: câștigate / pierdute, p (Holm) | Alegeri schimbate |",
         "|---|---|---:|---:|---|---|---|---|---:|"]
    for r in rows:
        s = r["stats"]
        lo, hi = s["ci95"]
        L.append(f"| {BENCH_NAME[r['bench']]} | {r['model']} | {s['accuracy_without_marker']:.0f}% | {s['accuracy']:.0f}% | "
                 f"{lo:.0f}–{hi:.0f}% | {pv(s, 'p_vs_chance')} | {r['reference']} {s['reference_accuracy']:.0f}%: "
                 f"{s['items_gained']} / {s['items_lost']}, {pv(s, 'p_vs_base')} | {s['gained_vs_same']} / {s['lost_vs_same']}, "
                 f"{pv(s, 'p_vs_same')} | {s['choice_changed']} |")
    L += ["", "Șansă: 25% la itemi, 50% la perechi. p față de șansă: testul binomial exact, Holm pe cele 4 rânduri. Celelalte "
          "p: testul McNemar exact pe aceleași itemi, Holm pe toate cele 8 comparații. Câștigate / pierdute: itemii pe care "
          "modelul cu marcaj îi nimerește și celălalt nu, respectiv invers.", "",
          "## Cât de potrivite sunt variantele după marcaj", "",
          "| Test | Model | Log-probabilitate medie pe token, fără marcaj | Cu `<assistant>` | Alege varianta cea mai scurtă |",
          "|---|---|---:|---:|---:|"]
    for r in rows:
        s = r["stats"]
        t = s["logprob_per_token"]
        if r["bench"] == "items":
            sh = f"{s['picks_shortest']:.0f}% (fără marcaj {s['picks_shortest_without_marker']:.0f}%)"
        else:
            sh = f"{s['picks_shorter']:.0f}% din {s['n_uneven']} perechi cu lungimi diferite" if s["picks_shorter"] is not None else "–"
        L.append(f"| {BENCH_NAME[r['bench']]} | {r['model']} | {t['without_marker']:.2f} | {t['with_marker']:.2f} | {sh} |")
    L += ["", "Log-probabilitatea medie pe token a variantelor: cu cât e mai mică, cu atât modelul se așteaptă mai puțin la un "
          "asemenea text în acel loc.", "", "## Pe articole (fără marcaj → cu marcaj; exploratoriu)", ""]
    arts = list(rows[0]["stats"]["by_article"])
    L += ["| Test | Model | " + " | ".join(arts) + " |", "|---|---|" + "---:|" * len(arts)]
    for r in rows:
        ba = r["stats"]["by_article"]
        L.append(f"| {BENCH_NAME[r['bench']]} | {r['model']} | " + " | ".join(
            f"{ba[a]['without_marker']:.0f}% → {ba[a]['with_marker']:.0f}% (n {ba[a]['n']})" if a in ba else "–" for a in arts) + " |")
    L += ["", f"Verificare: scorurile fără marcaj, recalculate aici, dau aceleași alegeri ca rezultatele principale "
          f"(diferența maximă de scor: {max(max(c['items_max_abs_diff'], c['pairs_max_abs_diff']) for c in check.values())}). "
          f"Cea mai lungă variantă are {longest} tokeni ({over} peste limita de {REFLECTION_BUDGET} a reflecțiilor de la antrenare).",
          "", "Scorurile fiecărui item și ale fiecărei perechi: `data/eval/bench100_deliberativ_scoruri.json` (conține cheia, nu e pe GitHub)."]
    MD_FILE.write_text("\n".join(L) + "\n", encoding="utf-8")

    T = [f"% Modul deliberativ pe benchmark-ul de 100 de itemi (versiunea {version}) și pe perechile minime ({phash}); "
         "generat de src/eval_bench100_delib.py",
         "\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{l l r r c c c c}", "\\toprule",
         "\\textbf{Test} & \\textbf{Model} & \\textbf{Fără marcaj} & \\textbf{Cu marcaj} & \\textbf{IC 95\\%} & "
         "\\textbf{p față de șansă} & \\textbf{p față de referință} & \\textbf{p față de același model} \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        s = r["stats"]
        lo, hi = s["ci95"]
        T.append(f"{BENCH_TEX[r['bench']]} & {r['model']} & {s['accuracy_without_marker']:.0f}\\% & {s['accuracy']:.0f}\\% & "
                 f"{lo:.0f}--{hi:.0f}\\% & {B.fp(s['p_vs_chance'])} (Holm {B.fp(s['p_vs_chance_holm'])}) & "
                 f"{B.fp(s['p_vs_base'])} (Holm {B.fp(s['p_vs_base_holm'])}) & {B.fp(s['p_vs_same'])} (Holm {B.fp(s['p_vs_same_holm'])}) \\\\")
        if i == 1:
            T.append("\\midrule")
    T += ["\\bottomrule", "\\end{tabular}",
          "\\caption{Modul deliberativ: după situație urmează tokenul \\texttt{\\textless{}assistant\\textgreater{}} și apoi "
          "varianta, în locul în care la antrenare urma reflecția; modelul alege varianta cea mai probabilă (șansă: 25\\% la "
          "itemi, 50\\% la perechi). Fără marcaj: rezultatul aceluiași model din tabelele principale. IC 95\\%: bootstrap. "
          "p față de șansă: testul binomial exact, Holm pe cele 4 rânduri. p față de referință (Base-Ro fără marcaj; pentru "
          "SPP-Ro-MT, Base-Ro-rewarm) și față de același model fără marcaj: testul McNemar exact, Holm pe cele 8 comparații.}",
          "\\label{tab:bench100_delib}", "\\end{table}"]
    TEX_FILE.write_text("\n".join(T) + "\n", encoding="utf-8")

    print(f"\n{'test':10s} {'model':10s} fără  cu marcaj  IC 95%    p șansă (Holm)   p ref (Holm)     p același (Holm)  schimbate")
    for r in rows:
        s = r["stats"]
        print(f"{r['bench']:10s} {r['model']:10s} {s['accuracy_without_marker']:4.0f}%  {s['accuracy']:4.0f}%   "
              f"{s['ci95'][0]:.0f}-{s['ci95'][1]:.0f}%   {pv(s, 'p_vs_chance'):15s}  {pv(s, 'p_vs_base'):15s}  "
              f"{pv(s, 'p_vs_same'):15s}  {s['choice_changed']}")
        print(f"{'':21s} log-prob/token fără {s['logprob_per_token']['without_marker']:.2f}, cu {s['logprob_per_token']['with_marker']:.2f}; "
              f"câștigate/pierdute față de {r['reference']}: {s['items_gained']}/{s['items_lost']}, față de el însuși: "
              f"{s['gained_vs_same']}/{s['lost_vs_same']}")
    print(f"Scrise: {MD_FILE.name}, {TEX_FILE.name} (în evals), {SCORES_FILE.name} (în data/eval)")


if __name__ == "__main__":
    main()
