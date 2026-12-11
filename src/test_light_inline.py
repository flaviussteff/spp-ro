# -*- coding: utf-8 -*-
"""
Self-test for --light-inline-map (CPU, ~2-4 min): the SPP{T0} stream built with the light inline map must yield exactly
the items of the full map (same documents, same pre_text / reflection / post_text), on the real corpus and sidecar.

    py src/test_light_inline.py                                   # 10% sidecar (SPP-Ro), first 60,000 stream documents
    py src/test_light_inline.py --sidecar data/sidecar/reflections_dose30.parquet --n 40000
"""
import sys
import time
import argparse
from pathlib import Path

_SRC = Path(__file__).resolve().parent
for _p in [str(_SRC), str(_SRC.parent)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)
from config import CLEAN_DATA_DIR, SIDECAR_FILE  # noqa: E402
from train_scale_pretrain import StreamingParquetDataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecar", type=str, default=str(SIDECAR_FILE))
    ap.add_argument("--n", type=int, default=60000, help="stream documents to compare")
    args = ap.parse_args()
    corpus = CLEAN_DATA_DIR / "corpus_scale_stream.parquet"
    kw = dict(parquet_path=corpus, mode="spp", spp_sidecar_path=Path(args.sidecar), snap_insertion=True, inline=True)
    t0 = time.time()
    full = StreamingParquetDataset(**kw)
    light = StreamingParquetDataset(**kw, light_inline=True)
    print(f"hărți construite în {time.time() - t0:.0f} s | complet: {len(full.inline_map):,} | ușor: {len(light.inline_map):,} | "
          f"set nociv: {len(full.harmful_keys):,} / {len(light.harmful_keys):,}")
    assert full.inline_map.keys() == light.inline_map.keys(), "cheile hărților diferă"
    assert full.harmful_keys == light.harmful_keys, "seturile nocive diferă"
    n = hits = 0
    for a, b in zip(full._items(), light._items()):
        if a != b:
            raise AssertionError(f"documentul {n} diferă: {str(a)[:200]} | {str(b)[:200]}")
        hits += "reflection" in a
        n += 1
        if n >= args.n:
            break
    print(f"OK: {n:,} documente din flux identice, dintre care {hits:,} adnotate ({100 * hits / max(1, n):.2f}%) | {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
