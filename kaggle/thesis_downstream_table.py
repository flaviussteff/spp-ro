# -*- coding: utf-8 -*-
"""
LaTeX table of the downstream fine-tuning results for the thesis, built from the summary.json that
finetune_downstream.py --aggregate writes. An arrow marks a difference from Base-Ro that survives Holm.

  python kaggle/thesis_downstream_table.py kaggle/results_combinate/results   ->  evals/thesis_downstream_table.tex
"""
import sys
import json
from pathlib import Path

TASKS = [("laroseda", "LaRoSeDa", "accuracy"), ("offense", "RO-Offense", "accuracy"),
         ("moroco", "MOROCO", "accuracy"), ("rosts", "RO-STS", "pearson")]
OURS = ["Base-Ro", "SPP-Ro", "Filtered-Ro", "Base-Ro-rewarm", "SPP-Ro-MT"]
REFS = ["BERT-Ro", "RoBERT-small", "RoBERT-base", "RoBERT-large", "Qwen2.5-0.5B", "TF-IDF"]
KIND = {"BERT-Ro": "encoder", "RoBERT-small": "encoder", "RoBERT-base": "encoder", "RoBERT-large": "encoder",
        "Qwen2.5-0.5B": "decodor", "TF-IDF": "liniar"}
PARAMS = {"BERT-Ro": "124M", "RoBERT-small": "19M", "RoBERT-base": "115M", "RoBERT-large": "343M",
          "Qwen2.5-0.5B": "494M", "TF-IDF": "--"}
OUT = Path(__file__).resolve().parent.parent / "evals" / "thesis_downstream_table.tex"


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    src = Path(sys.argv[1])
    s = json.load(open(src / "summary.json", encoding="utf-8"))
    arrow = {(c["task"], c["a"]): ("$^{\\uparrow}$" if c["delta"] > 0 else "$^{\\downarrow}$")
             for c in s["comparisons"] if c["p_holm"] < 0.05}
    present = {m for t in s["tables"].values() for m in t}
    rows = [m for m in OURS if m in present] + [m for m in REFS if m in present]
    lines = [f"% Ajustare fină pe patru sarcini; generat de kaggle/thesis_downstream_table.py din {src.as_posix()}/summary.json",
             "\\begin{table}[htbp]", "\\centering", "\\small", "\\begin{tabular}{l l r c c c c}", "\\toprule",
             "\\textbf{Model} & \\textbf{Tip} & \\textbf{Parametri} & " + " & ".join(f"\\textbf{{{name}}}" for _, name, _ in TASKS) + " \\\\",
             "\\midrule"]
    first_ref = next((m for m in rows if m not in OURS), None)
    for m in rows:
        if m == first_ref and m != rows[0]:
            lines.append("\\midrule")
        cells = []
        for task, _, metric in TASKS:
            v = s["tables"].get(task, {}).get(m)
            if v is None:
                cells.append("--")
                continue
            mean, sd = v[metric]
            cells.append((f"{mean:.2f}" if v["n"] == 1 else f"{mean:.2f} $\\pm$ {sd:.2f}") + arrow.get((task, m), ""))
        kind, params = ("al nostru", "88M") if m in OURS else (KIND.get(m, ""), PARAMS.get(m, ""))
        lines.append(f"{m} & {kind} & {params} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              "\\caption{Ajustare fină pe patru sarcini în limba română: media $\\pm$ abaterea standard pe 3 seed-uri, pe setul de test, "
              "cu epoca aleasă pe dev. Acuratețe pentru LaRoSeDa, RO-Offense și MOROCO, corelația Pearson pentru RO-STS ($\\times 100$). "
              "Săgețile marchează diferențele față de Base-Ro, pe aceleași exemple de test, care rămân semnificative după corecția Holm "
              "în familia modelelor de referință ($\\uparrow$ mai bun, $\\downarrow$ mai slab). Între modelele noastre nicio diferență nu "
              "rămâne semnificativă după corecția Holm. TF-IDF: o singură rulare, regresie logistică pe n-grame de cuvinte și de caractere "
              "(similaritatea cosinus pentru RO-STS).}",
              "\\label{tab:downstream}", "\\end{table}"]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
