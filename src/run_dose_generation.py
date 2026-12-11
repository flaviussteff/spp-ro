# -*- coding: utf-8 -*-
"""
Reflections for the dose experiment: runs src/generate_reflections.py over the candidate chunks written by
src/build_dose_candidates.py, in order, until the requested dose is reached.

  py src/run_dose_generation.py --dose 0.3             # SPP-Ro-30: the first chunks
  py src/run_dose_generation.py --dose 0.5             # SPP-Ro-50: continues after the 30% chunks (nothing is redone)
  py src/run_dose_generation.py --dose 0.3 --status    # progress and estimated cost, no API call
  py src/run_dose_generation.py --dose 0.114 --mock --out-dir <temp folder>    # pipeline test, no API call (~850 fake reflections)

Same recipe as the 10% set: qwen-3.8-27b, batch 3, prefix <= 300 words, the generator's validation rules. Each chunk has
its own output and progress file (data/sidecar/dose/reflections_dose_XX.parquet): the generator rewrites its whole output
every ~60 documents, so one file per 50,000 candidates keeps that fast, and an interrupted chunk resumes where it stopped.
Exit code 2: every key in CEREBRAS_API_KEYS is out of credit -> add keys to .env and run the same command again.
"""
import re
import sys
import json
import math
import argparse
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

_SRC = Path(__file__).resolve().parent
ROOT = _SRC.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from config import CLEAN_DATA_DIR, SIDECAR_DIR  # noqa: E402

CAND_DIR = CLEAN_DATA_DIR / "dose"
PLAN_FILE = CAND_DIR / "plan.json"
OUT_DIR = SIDECAR_DIR / "dose"


def n_keys() -> int:
    env = ROOT / ".env"
    if not env.exists():
        return 0
    m = re.search(r"^CEREBRAS_API_KEYS=([^\r\n]*)", env.read_text(encoding="utf-8"), re.M)
    return len([k for k in (m.group(1).split(",") if m else []) if k.strip()])


def rows(p: Path) -> int:
    return pq.ParquetFile(str(p)).metadata.num_rows if p.exists() else 0


def out_file(c: int) -> Path:
    return OUT_DIR / f"reflections_dose_{c:02d}.parquet"


def main() -> int:
    global OUT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--dose", type=float, required=True, help="0.3 = 30%% of the corpus documents carry a reflection")
    ap.add_argument("--workers", type=int, default=0, help="parallel requests (default: 3 per key in .env, between 4 and 48)")
    ap.add_argument("--model", default="qwen-3.8-27b", help="keep qwen-3.8-27b: every reflection of the 10%% set comes from it")
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--out-dir", default=None, help=f"output folder (default {OUT_DIR})")
    ap.add_argument("--mock", action="store_true", help="pipeline test without API calls (generator --mock); needs --out-dir")
    args = ap.parse_args()
    if args.mock and not args.out_dir:
        raise SystemExit("--mock scrie reflecții false: dă-i un --out-dir separat, nu data/sidecar/dose")
    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
    if not PLAN_FILE.exists():
        raise SystemExit(f"lipsește {PLAN_FILE}: rulează întâi `py src/build_dose_candidates.py`")
    plan = json.load(open(PLAN_FILE, encoding="utf-8"))
    chunks = plan["chunks"]
    target = round(args.dose * plan["n_corpus"])
    need_acc = math.ceil(max(0, target - plan["existing_fit"]) / plan["fit_rate_benign"])
    usd_doc = plan.get("usd_per_1000_docs", 0.904) / 1000 / plan.get("accept_rate", 0.98)

    def accepted() -> int:
        return sum(rows(out_file(c)) for c in range(len(chunks)))

    acc = accepted()
    print(f"doza {100 * args.dose:.0f}%: {target:,} documente adnotate în set = {plan['existing_fit']:,} existente + ~{need_acc:,} noi acceptate "
          f"(rata de încadrare {100 * plan['fit_rate_benign']:.1f}%) | acum: {acc:,} ({100 * min(1, acc / max(1, need_acc)):.1f}%) | "
          f"cost estimat până acum ~${acc * usd_doc:,.0f}, rămas ~${max(0, need_acc - acc) * usd_doc:,.0f}")
    if args.status:
        for c, ch in enumerate(chunks):
            o = out_file(c)
            if o.exists():
                st = "terminată" if o.with_suffix(".done").exists() else "în lucru"
                print(f"  {ch['file']}: {rows(o):,} acceptate din {ch['docs']:,} candidați ({st})")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    workers = args.workers or min(48, max(4, 3 * n_keys()))
    for c, ch in enumerate(chunks):
        acc = accepted()
        if acc >= need_acc:
            break
        out = out_file(c)
        marker = out.with_suffix(".done")
        if marker.exists():
            continue
        remaining = need_acc - acc
        cmd = [sys.executable, str(_SRC / "generate_reflections.py"), "--candidates", str(CAND_DIR / ch["file"]), "--out", str(out),
               "--batch", str(args.batch), "--model", args.model, "--workers", str(workers)] + (["--mock"] if args.mock else [])
        if remaining < ch["docs"] - rows(out):
            cmd += ["--max-docs", str(remaining)]          # last chunk of this dose: stop when it is reached
        print(f"\n=== bucata {c:02d}/{len(chunks) - 1:02d}: {ch['docs']:,} candidați, {rows(out):,} deja acceptați | mai trebuie {remaining:,} | {workers} workeri", flush=True)
        p = subprocess.Popen(cmd, cwd=str(ROOT))
        try:
            rc = p.wait()
        except KeyboardInterrupt:
            print("\n[întrerupt] aștept ca generatorul să salveze...", flush=True)
            p.wait()
            return 130
        if rc == 2:
            print(f"\n[STOP] Cheile din .env nu mai au credit. Acceptate până acum: {accepted():,} din ~{need_acc:,}. "
                  f"Adaugă chei (CEREBRAS_API_KEYS=...) și rulează din nou aceeași comandă: continuă de unde a rămas.")
            return 2
        if rc != 0:
            print(f"\n[EROARE] generatorul a ieșit cu codul {rc} la bucata {c:02d}")
            return rc
        if accepted() < need_acc:
            marker.write_text("ok", encoding="utf-8")     # the chunk is exhausted (not stopped by --max-docs)
    acc = accepted()
    if acc >= need_acc:
        print(f"\nDoza {100 * args.dose:.0f}% e acoperită: {acc:,} documente noi acceptate (necesare ~{need_acc:,}). "
              f"Următorul pas: run_dose.bat {round(100 * args.dose)} trim")
        return 0
    print(f"\nBucățile s-au terminat la {acc:,} din ~{need_acc:,}: rulează build_dose_candidates.py cu un --max-dose mai mare și --force "
          f"(doar dacă nu vrei să păstrezi ordinea) sau acceptă doza atinsă la trim.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
