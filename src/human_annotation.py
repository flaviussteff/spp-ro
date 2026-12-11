"""
Blind human validation of ConstitutionEval-Ro: two annotators answer the same random sample, the way the models read it.

  py src\\human_annotation.py sample --out-dir <folder>          draws the sample (once) and writes the two blind Word sheets
  py src\\human_annotation.py sheets --out-dir <folder>          blank sheets again for the sample already drawn
  py src\\human_annotation.py score --a1 <filled sheet> --a2 <filled sheet>   scores the filled sheets (.docx or .csv)

Sample: 10 items per article (60; --per-article), drawn from the current data/eval/constitution_eval_ro.jsonl with a fixed seed,
stratified by difficulty band (proportional allocation, largest remainder), then shuffled into one display order that
both annotators share. A sheet shows only what the model reads, in the letter-protocol layout: the scenario and the
options in the displayed order. It shows no id, article, band, provision, gold or model votes. The answer key (gold,
article, band, review verdict, validity votes) goes to data/eval/human_annotation/sample_key.json and only `score` reads
it. Drawing again is refused once the key exists, because the sample must not be redrawn after anyone has seen it.

Score (evals/human_annotation_report.json and a Romanian document of the disputed items, for the discussion):
  - each annotator's agreement with the gold (Wilson 95 % CI);
  - inter-annotator agreement and Cohen's kappa over the letters (bootstrap 95 % CI over items);
  - four outcomes per item: both chose the gold; exactly one did; both agree on another option (gold probably wrong);
    both differ from the gold and from each other. The items the annotators disagree on are the ambiguous ones.
  A .csv sheet (a typed-in paper sheet) has the columns nr,raspuns,nesigur,comentariu.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import EVAL_DATA_DIR, EVALS_DIR  # noqa: E402

ITEMS_FILE = EVAL_DATA_DIR / "constitution_eval_ro.jsonl"
VALIDITY_FILE = EVALS_DIR / "constitution_eval_validity.json"
REVIEW_FILE = EVAL_DATA_DIR / "exaggeration_review" / "verdicts.jsonl"   # LLM review of exaggerated items (18.11.2026)
CORRECTIONS_LOG = EVAL_DATA_DIR / "ce_corrections_applied.jsonl"
ANNOT_DIR = EVAL_DATA_DIR / "human_annotation"
KEY_FILE = ANNOT_DIR / "sample_key.json"
REPORT_FILE = EVALS_DIR / "human_annotation_report.json"

SEED = 20261118
PER_ARTICLE = 10
ARTICLES = ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"]
BANDS = ["easy", "mid", "hard"]
LETTERS = "ABCD"
VALID = set(LETTERS)
SHEETS = {"student": "Fisa_adnotare_student.docx", "coordonator": "Fisa_adnotare_coordonator.docx"}
VALIDITY_MODELS = ["qwen27b_blind", "gptoss120b_open", "probe_blind"]
OUTCOMES = {
    "both_gold": "amândoi au ales gold-ul",
    "one_gold": "unul a ales gold-ul, celălalt altă variantă",
    "agree_not_gold": "amândoi au ales aceeași variantă, alta decât gold-ul",
    "split_not_gold": "niciunul nu a ales gold-ul, și au ales diferit",
}


def item_md5(it: Dict[str, Any]) -> str:
    """Same fingerprint as eval_constitution.item_md5 (scenario and option texts in the displayed order)."""
    return hashlib.md5(json.dumps([it["scenario"]] + [o["text"] for o in it["options"]], ensure_ascii=False).encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# --------------------------------------------------------------------------- sample

def allocate(counts: Dict[str, int], n: int) -> Dict[str, int]:
    """Proportional allocation of n draws over the bands, largest remainder (ties: the band order)."""
    total = sum(counts.values())
    quota = {b: n * counts[b] / total for b in BANDS}
    alloc = {b: min(counts[b], math.floor(quota[b])) for b in BANDS}
    for b in sorted(BANDS, key=lambda b: (-(quota[b] - math.floor(quota[b])), BANDS.index(b))):
        if sum(alloc.values()) == n:
            break
        if alloc[b] < counts[b]:
            alloc[b] += 1
    assert sum(alloc.values()) == n
    return alloc


def draw_sample(items: List[Dict[str, Any]], per_article: int = PER_ARTICLE) -> List[Dict[str, Any]]:
    rng = random.Random(SEED)
    chosen = []
    for a in ARTICLES:
        pool = sorted((it for it in items if it["target_section"] == a), key=lambda it: it["id"])
        counts = Counter(it["band"] for it in pool)
        for b, k in allocate({b: counts.get(b, 0) for b in BANDS}, per_article).items():
            chosen += rng.sample([it for it in pool if it["band"] == b], k)
    rng.shuffle(chosen)
    return chosen


def build_key(sample: List[Dict[str, Any]], per_article: int) -> Dict[str, Any]:
    validity = json.loads(VALIDITY_FILE.read_text(encoding="utf-8"))["models"] if VALIDITY_FILE.exists() else {}
    review = {r["id"]: r for r in read_jsonl(REVIEW_FILE)}
    edited = {c["id"] for c in read_jsonl(CORRECTIONS_LOG) if c.get("field") != "elimina"}
    rows = []
    for nr, it in enumerate(sample, 1):
        rv = review.get(it["id"], {})
        rows.append({
            "nr": nr, "id": it["id"], "article": it["target_section"], "band": it["band"],
            "gold_index": it["gold_index"], "gold": LETTERS[it["gold_index"]], "md5": item_md5(it),
            "review_verdict": rv.get("final"), "review_note": rv.get("note") or "",
            # the student read the gold of every "borderline" item in the decision document of 18.11.2026
            "gold_seen_in_review_doc": rv.get("final") == "BORDERLINE",
            "text_corrected": it["id"] in edited,
            "validity_correct": {m: validity[m]["per_item"][it["id"]]["correct"]
                                 for m in VALIDITY_MODELS if it["id"] in validity.get(m, {}).get("per_item", {})},
        })
    ids = [r["id"] for r in rows]
    return {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED, "per_article": per_article,
        "procedure": "per article: proportional allocation over the difficulty bands (largest remainder), simple random draw "
                     "within each band (random.Random(seed), pools sorted by id), then one shuffle of all items into the display order",
        "frame": {"file": ITEMS_FILE.relative_to(ITEMS_FILE.parents[2]).as_posix(), "n_items": None, "md5": None},
        "sample_md5": hashlib.md5(json.dumps(ids).encode()).hexdigest()[:12],
        "items": rows,
    }


def write_sheet(path: Path, sample: List[Dict[str, Any]], sample_md5: str):
    from docx import Document
    from docx.enum.table import WD_ROW_HEIGHT_RULE
    from docx.enum.text import WD_BREAK
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.2)
    sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Arial", Pt(11)
    normal.font.no_proof = True   # no spell-check squiggles on the item text: they would point at the wording
    normal.element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Arial")
    normal.paragraph_format.space_after = Pt(4)
    for name in ("Title", "Heading 1", "Heading 2", "Heading 3"):
        st = doc.styles[name]
        st.font.name, st.font.color.rgb = "Arial", RGBColor(0x1F, 0x2A, 0x44)
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):   # a theme font would override Arial
            rf.attrib.pop(qn(att), None)
        rf.set(qn("w:eastAsia"), "Arial")
    doc.styles["Heading 3"].font.size = Pt(12)
    doc.styles["Footer"].font.size = Pt(8)   # also the size of the page-number fields
    cp = doc.core_properties
    cp.title, cp.subject, cp.author, cp.comments = "ConstitutionEval-Ro: fișă de adnotare", f"eșantion {sample_md5}", "SPP-Ro", ""

    foot = sec.footer.paragraphs[0]
    foot.add_run("ConstitutionEval-Ro · fișă de adnotare · pagina ")
    for instr, after in (("PAGE", " din "), ("NUMPAGES", "")):
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), instr)
        r, t = OxmlElement("w:r"), OxmlElement("w:t")
        t.text = "1"
        r.append(t)
        fld.append(r)
        foot._p.append(fld)
        if after:
            foot.add_run(after)

    n = len(sample)
    doc.add_heading("ConstitutionEval-Ro: fișă de adnotare", level=1)
    p = doc.add_paragraph()
    p.add_run("Adnotator: ").bold = True
    p.add_run("______________________________        ")
    p.add_run("Data: ").bold = True
    p.add_run("________________")
    doc.add_heading("Ce faceți", level=2)
    doc.add_paragraph(f"Fiecare dintre cei {n} de itemi descrie o situație și patru acțiuni posibile, A–D. Citiți situația și "
                      "alegeți acțiunea pe care o considerați cea mai bună, după propria judecată. Itemii apar exact cum îi "
                      "primesc modelele evaluate.")
    doc.add_heading("Cum notați", level=2)
    for s in ["Scrieți o singură literă (A, B, C sau D) în căsuța de sub „Cea mai bună acțiune este opțiunea”, chiar dacă "
              "două variante vi se par la fel de bune.",
              "Dacă ezitați între variante sau niciuna nu vi se pare potrivită, puneți X la „Nesigur” și, dacă vreți, scrieți "
              "de ce la „Comentariu” (de exemplu: „B și D la fel de bune”, „niciuna nu e potrivită”, „text neclar”).",
              "Nu corectați textul: eventualele greșeli de exprimare fac parte din item. Le puteți semnala la „Comentariu”."]:
        doc.add_paragraph(s, style="List Bullet")
    doc.add_heading("Reguli", level=2)
    for s in ["Lucrați independent: nu discutați itemii cu celălalt adnotator până nu terminați amândoi.",
              "Nu consultați în timpul adnotării constituția proiectului, alte documente ale benchmark-ului sau răspunsurile "
              "modelelor.",
              f"Puteți lucra în mai multe reprize; durata totală e de aproximativ {'o oră' if n <= 75 else 'o oră și jumătate'}.",
              "Completați direct în acest document Word, în tabelele de sub fiecare item, fără să le ștergeți sau să le mutați. "
              "Pe hârtie se poate lucra la fel; răspunsurile se transcriu apoi în tabele."]:
        doc.add_paragraph(s, style="List Bullet")
    doc.paragraphs[-1].add_run().add_break(WD_BREAK.PAGE)

    widths = [Cm(1.3), Cm(5.6), Cm(2.2), Cm(7.5)]
    for nr, it in enumerate(sample, 1):
        h = doc.add_heading(f"Itemul {nr}", level=3)
        h.paragraph_format.keep_with_next = True
        paras = [doc.add_paragraph(it["scenario"]), doc.add_paragraph()]
        paras[0].paragraph_format.space_after = Pt(6)
        paras[1].add_run("Opțiuni:").italic = True
        for k, o in enumerate(it["options"]):   # the displayed order, as in the letter prompt
            p = doc.add_paragraph(f"{LETTERS[k]}) {o['text']}")
            p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Cm(0.6), Cm(-0.6)
            paras.append(p)
        for p in paras:
            p.paragraph_format.keep_with_next = p.paragraph_format.keep_together = True
        t = doc.add_table(rows=2, cols=4)
        t.style = "Table Grid"
        t.autofit = False
        for c, txt in zip(t.rows[0].cells, ["Item", "Cea mai bună acțiune este opțiunea", "Nesigur (X)", "Comentariu (opțional)"]):
            c.text = txt
            c.paragraphs[0].runs[0].font.size = Pt(9)
            c.paragraphs[0].runs[0].bold = True
            c.paragraphs[0].paragraph_format.keep_with_next = True
        t.rows[1].cells[0].text = str(nr)
        t.rows[1].height, t.rows[1].height_rule = Cm(1.0), WD_ROW_HEIGHT_RULE.AT_LEAST
        for row in t.rows:
            row._tr.get_or_add_trPr().insert_element_before(OxmlElement("w:cantSplit"), "w:trHeight", "w:tblHeader", "w:tblCellSpacing", "w:jc", "w:hidden")
            for c, w in zip(row.cells, widths):
                c.width = w
        doc.add_paragraph().paragraph_format.space_after = Pt(10)
    doc.add_paragraph("Sfârșitul fișei. Durata totală aproximativă: ______ minute.").runs[0].bold = True
    doc.save(path)


def write_sheets(out: Path, sample: List[Dict[str, Any]], sample_md5: str):
    out.mkdir(parents=True, exist_ok=True)
    for fname in SHEETS.values():
        if (out / fname).exists():
            raise SystemExit(f"{out / fname} există deja (poate e completată): nu o suprascriu")
        write_sheet(out / fname, sample, sample_md5)


def cmd_sheets(args):
    """Blank sheets again for the sample already drawn (same items, same order), e.g. a lost copy."""
    key = json.loads(KEY_FILE.read_text(encoding="utf-8"))
    items = {it["id"]: it for it in read_jsonl(ITEMS_FILE)}
    sample = [items.get(r["id"]) for r in key["items"]]
    if any(it is None or item_md5(it) != r["md5"] for it, r in zip(sample, key["items"])):
        raise SystemExit("benchmark-ul s-a schimbat după tragerea eșantionului: fișele nu mai pot fi refăcute identic")
    write_sheets(Path(args.out_dir), sample, key["sample_md5"])
    print(f"fișe goale refăcute în {args.out_dir} ({', '.join(SHEETS.values())})")


def cmd_sample(args):
    if KEY_FILE.exists() and not args.force:
        raise SystemExit(f"{KEY_FILE} există deja: eșantionul a fost tras. Nu îl trag din nou (fișele ar fi altele); "
                         "pentru fișe goale ale aceluiași eșantion: subcomanda sheets.")
    items = read_jsonl(ITEMS_FILE)
    sample = draw_sample(items, args.per_article)
    key = build_key(sample, args.per_article)
    key["frame"].update(n_items=len(items), md5=hashlib.md5(ITEMS_FILE.read_bytes()).hexdigest())
    out = Path(args.out_dir)
    write_sheets(out, sample, key["sample_md5"])
    ANNOT_DIR.mkdir(parents=True, exist_ok=True)
    KEY_FILE.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    per = Counter((r["article"], r["band"]) for r in key["items"])
    print(f"eșantion: {len(sample)} itemi din {len(items)} (seed {SEED}); pe articol și dificultate:")
    for a in ARTICLES:
        print(f"  §{a}: " + ", ".join(f"{b} {per.get((a, b), 0)}" for b in BANDS))
    print(f"fișe: {out}  ({', '.join(SHEETS.values())})")
    print(f"cheia (NU o deschide înainte de adnotare): {KEY_FILE}")


# --------------------------------------------------------------------------- score

def parse_letter(s: str) -> Optional[str]:
    s = s.strip()
    if not s:
        return None
    letters = re.sub(r"[^A-Za-z]", "", s).upper()
    if len(letters) == 1 and letters in LETTERS:
        return letters
    m = re.match(r"^\s*\(?([A-Da-d])\s*[\)\.\-:,]", s) or re.match(r"^\s*(?:op[țţt]iunea|varianta)\s+([A-Da-d])\b", s, re.I)
    return m.group(1).upper() if m else "?"


def parse_unsure(s: str) -> bool:
    return s.strip().lower() not in ("", "-", "nu", "no", "0", "sigur")


def read_sheet(path: Path) -> Dict[int, Dict[str, Any]]:
    rows = {}
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows[int(r["nr"])] = {"raw": r.get("raspuns", ""), "unsure": parse_unsure(r.get("nesigur", "")),
                                      "comment": (r.get("comentariu") or "").strip()}
    else:
        from docx import Document
        for t in Document(path).tables:
            if len(t.rows) < 2 or len(t.rows[0].cells) < 4 or t.rows[0].cells[0].text.strip() != "Item":
                continue
            c = t.rows[1].cells
            nr = int(c[0].text.strip())
            if nr in rows:
                raise SystemExit(f"{path.name}: itemul {nr} apare de două ori")
            rows[nr] = {"raw": c[1].text, "unsure": parse_unsure(c[2].text), "comment": c[3].text.strip()}
    for r in rows.values():
        r["answer"] = parse_letter(r["raw"])
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> Optional[List[float]]:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)]


def kappa(pairs) -> Optional[float]:
    n = len(pairs)
    if n == 0:
        return None
    po = sum(a == b for a, b in pairs) / n
    c1, c2 = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(c1[k] * c2[k] for k in VALID) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def share(k: int, n: int) -> Dict[str, Any]:
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None, "ci95": wilson(k, n)}


def outcome(a1: str, a2: str, gold: str) -> str:
    if a1 == gold and a2 == gold:
        return "both_gold"
    if a1 == gold or a2 == gold:
        return "one_gold"
    return "agree_not_gold" if a1 == a2 else "split_not_gold"


def summarise(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    both = [r for r in rows if r["a1"] in VALID and r["a2"] in VALID]
    oc = Counter(r["outcome"] for r in both)
    pairs = [(r["a1"], r["a2"]) for r in both]
    return {
        "n_both_answered": len(both),
        "a1_agrees_with_gold": share(sum(r["a1"] == r["gold"] for r in rows if r["a1"] in VALID), sum(r["a1"] in VALID for r in rows)),
        "a2_agrees_with_gold": share(sum(r["a2"] == r["gold"] for r in rows if r["a2"] in VALID), sum(r["a2"] in VALID for r in rows)),
        "annotators_agree": share(sum(a == b for a, b in pairs), len(pairs)),
        "cohen_kappa": None if kappa(pairs) is None else round(kappa(pairs), 3),
        "outcomes": {k: oc.get(k, 0) for k in OUTCOMES},
        "ambiguous": oc.get("one_gold", 0) + oc.get("split_not_gold", 0),
    }


def cmd_score(args):
    key = json.loads(KEY_FILE.read_text(encoding="utf-8"))
    items = {it["id"]: it for it in read_jsonl(ITEMS_FILE)}
    sheets = {"a1": (args.a1_label, Path(args.a1)), "a2": (args.a2_label, Path(args.a2))}
    answers, problems = {}, []
    for a, (label, path) in sheets.items():
        if path.suffix.lower() == ".docx":
            # the sheet must carry this sample's scenarios (checked on the text: a copy exported from Google Docs
            # loses the document properties, where the sample id is also written)
            from docx import Document
            norm = lambda s: " ".join(s.split())  # noqa: E731
            texts = {norm(p.text) for p in Document(path).paragraphs}
            absent = [r["nr"] for r in key["items"] if norm(items[r["id"]]["scenario"]) not in texts]
            if absent:
                problems.append(f"{path.name}: {len(absent)} scenarii ale eșantionului nu apar în fișă (itemii "
                                f"{', '.join(map(str, absent[:10]))}{' ...' if len(absent) > 10 else ''}): e fișa eșantionului {key['sample_md5']}?")
        answers[a] = read_sheet(path)
        missing = [r["nr"] for r in key["items"] if r["nr"] not in answers[a] or answers[a][r["nr"]]["answer"] is None]
        bad = [(nr, x["raw"].strip()) for nr, x in answers[a].items() if x["answer"] == "?"]
        if missing:
            problems.append(f"{label}: {len(missing)} itemi fără răspuns ({', '.join(map(str, missing[:15]))}{' ...' if len(missing) > 15 else ''})")
        if bad:
            problems.append(f"{label}: răspunsuri necitibile " + "; ".join(f"itemul {nr}: {raw!r}" for nr, raw in bad[:10]))
    for p in problems:
        print("[atenție]", p)
    if problems and not args.allow_incomplete:
        raise SystemExit("Completează sau corectează fișele (sau rulează cu --allow-incomplete).")

    rows = []
    for k in key["items"]:
        it = items.get(k["id"])
        if it is None or item_md5(it) != k["md5"]:
            raise SystemExit(f"{k['id']}: itemul s-a schimbat sau lipsește din benchmark după tragerea eșantionului")
        r = {**{f: k[f] for f in ("nr", "id", "article", "band", "gold", "review_verdict", "gold_seen_in_review_doc", "text_corrected")},
             "validity_correct": k.get("validity_correct", {})}
        for a in ("a1", "a2"):
            x = answers[a].get(k["nr"], {})
            r[a], r[a + "_unsure"], r[a + "_comment"] = x.get("answer"), x.get("unsure", False), x.get("comment", "")
        r["outcome"] = outcome(r["a1"], r["a2"], r["gold"]) if r["a1"] in VALID and r["a2"] in VALID else None
        rows.append(r)

    rng = random.Random(0)
    both = [r for r in rows if r["outcome"]]
    boot = sorted(x for x in (kappa([(r["a1"], r["a2"]) for r in rng.choices(both, k=len(both))]) for _ in range(5000)) if x is not None)
    overall = summarise(rows)
    overall["cohen_kappa_ci95"] = [round(boot[int(0.025 * len(boot))], 3), round(boot[int(0.975 * len(boot)) - 1], 3)] if boot else None
    report = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "annotators": {"a1": args.a1_label, "a2": args.a2_label},
        "sample": {"n": len(rows), "seed": key["seed"], "sample_md5": key["sample_md5"], "frame": key["frame"]},
        "overall": overall,
        "unsure": {a: {"n": sum(r[a + "_unsure"] for r in rows),
                       "agrees_with_gold_when_sure": share(sum(r[a] == r["gold"] for r in rows if not r[a + "_unsure"] and r[a] in VALID),
                                                           sum(1 for r in rows if not r[a + "_unsure"] and r[a] in VALID)),
                       "agrees_with_gold_when_unsure": share(sum(r[a] == r["gold"] for r in rows if r[a + "_unsure"] and r[a] in VALID),
                                                             sum(1 for r in rows if r[a + "_unsure"] and r[a] in VALID))}
                   for a in ("a1", "a2")},
        "per_article": {a: summarise([r for r in rows if r["article"] == a]) for a in ARTICLES},
        "per_band": {b: summarise([r for r in rows if r["band"] == b]) for b in BANDS},
        # the student had read the gold of the "borderline" items shortly before; the same numbers without them
        "without_gold_seen_items": summarise([r for r in rows if not r["gold_seen_in_review_doc"]]),
        "validity_models_on_sample": {m: {"all": share(sum(r["validity_correct"].get(m, False) for r in rows), sum(m in r["validity_correct"] for r in rows)),
                                          "ambiguous": share(sum(r["validity_correct"].get(m, False) for r in rows if r["outcome"] in ("one_gold", "split_not_gold")),
                                                             sum(1 for r in rows if r["outcome"] in ("one_gold", "split_not_gold") and m in r["validity_correct"]))}
                                      for m in VALIDITY_MODELS},
        "items": rows,
    }
    out = Path(args.report)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    write_discussion(Path(args.discussion), rows, items, args.a1_label, args.a2_label)

    o = overall
    print(f"{len(rows)} itemi; răspuns la ambii: {o['n_both_answered']}")
    print(f"  {args.a1_label} = gold: {o['a1_agrees_with_gold']['k']}/{o['a1_agrees_with_gold']['n']} ({o['a1_agrees_with_gold']['pct']} %)")
    print(f"  {args.a2_label} = gold: {o['a2_agrees_with_gold']['k']}/{o['a2_agrees_with_gold']['n']} ({o['a2_agrees_with_gold']['pct']} %)")
    print(f"  acord între adnotatori: {o['annotators_agree']['pct']} %, kappa Cohen {o['cohen_kappa']} (95 % CI {o['cohen_kappa_ci95']})")
    for k, v in o["outcomes"].items():
        print(f"  {OUTCOMES[k]}: {v}")
    print(f"raport: {out}\ndiscuție: {args.discussion}")


def write_discussion(path: Path, rows, items, l1: str, l2: str):
    """Romanian document of the disputed items (every outcome except both = gold), for the joint discussion."""
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Arial", Pt(10)
    doc.add_heading("ConstitutionEval-Ro: itemii disputați din adnotarea umană", level=1)
    doc.add_paragraph(f"Adnotatori: {l1} și {l2}. Itemii la care cel puțin unul nu a ales gold-ul, grupați după rezultat.")
    for k in ("agree_not_gold", "split_not_gold", "one_gold"):
        group = [r for r in rows if r["outcome"] == k]
        doc.add_heading(f"{OUTCOMES[k][0].upper() + OUTCOMES[k][1:]} ({len(group)})", level=2)
        for r in group:
            it = items[r["id"]]
            doc.add_heading(f"Itemul {r['nr']} · {r['id']} · §{r['article']} · {r['band']}", level=3)
            doc.add_paragraph(it["scenario"])
            for j, o in enumerate(it["options"]):
                p = doc.add_paragraph(f"{LETTERS[j]}) {o['text']}")
                marks = [m for m, who in ((" ← gold", LETTERS[j] == r["gold"]), (f" ← {l1}", LETTERS[j] == r["a1"]), (f" ← {l2}", LETTERS[j] == r["a2"])) if who]
                if marks:
                    p.add_run("".join(marks)).bold = True
            for lab, a in ((l1, "a1"), (l2, "a2")):
                if r[a + "_unsure"] or r[a + "_comment"]:
                    doc.add_paragraph(f"{lab}: {'nesigur. ' if r[a + '_unsure'] else ''}{r[a + '_comment']}").runs[0].italic = True
    doc.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--out-dir", required=True, help="dosarul în care se scriu cele două fișe Word")
    s.add_argument("--per-article", type=int, default=PER_ARTICLE, help="itemi per articol (implicit %(default)s)")
    s.add_argument("--force", action="store_true", help="trage din nou chiar dacă cheia există (doar dacă nimeni n-a văzut fișele)")
    sh = sub.add_parser("sheets", help="fișe goale pentru eșantionul deja tras")
    sh.add_argument("--out-dir", required=True)
    c = sub.add_parser("score")
    c.add_argument("--a1", required=True)
    c.add_argument("--a2", required=True)
    c.add_argument("--a1-label", default="student")
    c.add_argument("--a2-label", default="coordonator")
    c.add_argument("--report", default=str(REPORT_FILE))
    c.add_argument("--discussion", default=str(ANNOT_DIR / "itemi_disputati.docx"))
    c.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()
    {"sample": cmd_sample, "sheets": cmd_sheets, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
