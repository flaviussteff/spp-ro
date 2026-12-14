# -*- coding: utf-8 -*-
"""Builds the Kaggle notebooks from finetune_downstream.py (the script is embedded with %%writefile, so a notebook is
self-contained). Run from anywhere after changing the script:

  python kaggle/build_notebook.py              # spp_ro_downstream.ipynb (our models) and spp_ro_downstream_referinte.ipynb
"""
import json
from pathlib import Path

KDIR = Path(__file__).resolve().parent
SCRIPT = (KDIR / "finetune_downstream.py").read_text(encoding="utf-8").replace("\r\n", "\n")

VARIANTS = {
    "spp_ro_downstream.ipynb": dict(
        intro="""
# SPP-Ro: fine-tuning pe sarcini românești (Kaggle, 2×T4)

Aceeași rețetă de fine-tuning pentru modelele SPP-Ro (Base-Ro, SPP-Ro, Filtered-Ro, SPP-Ro-MT, Base-Ro-rewarm) și pentru
BERT-Ro, pe patru sarcini: **LaRoSeDa** (sentiment), **RO-Offense** (limbaj ofensator, 4 clase), **MOROCO** (topic, 6 clase),
**RO-STS** (similaritate, regresie); plus un baseline **TF-IDF** pe CPU. Se salvează predicția pe fiecare exemplu de test,
deci modelele se compară pe aceleași exemple (teste pe perechi față de Base-Ro, Holm).

**Înainte de rulare** (panoul din dreapta, *Settings*):
1. *Accelerator*: **GPU T4 x2**
2. *Internet*: **On** (Kaggle cere telefonul verificat pe cont)

Apoi **Save Version → Save & Run All (Commit)**: rulează în fundal (maximum 12 h), nu trebuie să ții browserul deschis.
Durata estimată: ~4 h pentru tot (2 GPU-uri în paralel).

**Rezultate**: tab-ul *Output* al versiunii: `results.zip` și `results/summary.md` (tabele + comparații).
**Reluare**: dacă o sesiune se oprește, *Add Input → Your Work →* output-ul versiunii anterioare și rulează din nou:
celula 2 copiază rulările terminate, care sunt sărite.
""",
        jobs="""GPU_JOBS = {          # GPU -> listă de (modele, seed-uri), rulate una după alta
    0: [("Base-Ro,SPP-Ro,Filtered-Ro", "0,1,2")],
    1: [("SPP-Ro-MT,Base-Ro-rewarm,BERT-Ro", "0,1,2")],
}
RUN_TFIDF = True      # baseline-ul TF-IDF pe CPU, în paralel
EXTRA = []            # ex. ["--epochs", "2"]; pentru modelele de doză, după upload: GPU_JOBS = {0: [("SPP-Ro-30", "0,1,2")], 1: [("SPP-Ro-50", "0,1,2")]}""",
    ),
    "spp_ro_downstream_referinte.ipynb": dict(
        intro="""
# SPP-Ro: modele de referință pe aceleași sarcini (Kaggle, 2×T4)

Aceeași rețetă și aceleași sarcini ca în notebook-ul principal (`spp_ro_downstream.ipynb`), pentru trei modele de
referință: **RoBERT-small** (19M) și **RoBERT-base** (115M), encodere românești antrenate de la zero (Masala et al., 2020),
și **Qwen2.5-0.5B** (494M), un decodor multilingv de tip LLM. Qwen nu încape cu batch 32 pe un T4, așa că acumulează
gradientul pe bucăți de 4 (același batch de 32, aceeași actualizare).

**Înainte de rulare** (panoul din dreapta, *Settings*):
1. *Accelerator*: **GPU T4 x2**
2. *Internet*: **On**
3. Opțional, *Add Input → Your Work →* output-ul notebook-ului principal: atunci rezumatul de la final conține toate
   modelele și comparațiile față de Base-Ro. Fără el, rezumatul are doar modelele noi (comparațiile se fac și local, după descărcare).

Apoi **Save Version → Save & Run All (Commit)**. Durata estimată: ~6 h (Qwen e împărțit pe ambele GPU-uri). Dacă sesiunea
atinge limita de 12 h, rulările terminate rămân în output și se reiau ca mai jos.

**Rezultate**: tab-ul *Output*: `results.zip` și `results/summary.md`.
**Reluare**: dacă sesiunea se oprește, adaugă output-ul acestei versiuni ca Input și rulează din nou: rulările terminate sunt sărite.
""",
        jobs="""GPU_JOBS = {          # GPU -> listă de (modele, seed-uri), rulate una după alta
    0: [("Qwen2.5-0.5B", "0,1")],
    1: [("Qwen2.5-0.5B", "2"), ("RoBERT-small,RoBERT-base", "0,1,2")],
}
# opțional (~3 h în plus pe GPU 1): GPU_JOBS[1].append(("RoBERT-large", "0,1,2"))
RUN_TFIDF = False     # TF-IDF a rulat deja în notebook-ul principal
EXTRA = []""",
    ),
}

RESUME = """
# 2. Rulările terminate din versiunile anterioare (dacă le-ai adăugat ca Input) sunt copiate și vor fi sărite
import glob, os, shutil
os.makedirs("results", exist_ok=True)
n = 0
for f in glob.glob("/kaggle/input/**/results/*/*.json", recursive=True):
    dst = os.path.join("results", os.path.basename(os.path.dirname(f)), os.path.basename(f))
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(f, dst)
        n += 1
print(f"{n} rulări copiate din versiunile anterioare")
"""

LAUNCH = """
# 3. Pornire: pe fiecare GPU, rulările din listă una după alta; TF-IDF pe CPU
import os, sys, glob, time, shlex, subprocess, torch
{jobs}
TASKS = "laroseda,offense,moroco,rosts"

os.makedirs("logs", exist_ok=True)
if torch.cuda.device_count() < 2:
    GPU_JOBS = {{0: sum(GPU_JOBS.values(), [])}}
procs = {{}}
for gpu, jobs in GPU_JOBS.items():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")    # less memory fragmentation; same computation
    chain = " ; ".join(shlex.join([sys.executable, "finetune_downstream.py", "--models", m, "--tasks", TASKS, "--seeds", s,
                                   "--out", "results", *EXTRA]) for m, s in jobs)
    procs[f"gpu{{gpu}}"] = subprocess.Popen(["bash", "-c", chain], env=env,
                                          stdout=open(f"logs/gpu{{gpu}}.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)
if RUN_TFIDF:
    procs["tfidf"] = subprocess.Popen(
        [sys.executable, "finetune_downstream.py", "--tfidf", "--tasks", TASKS, "--out", "results"],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"),
        stdout=open("logs/tfidf.log", "a", encoding="utf-8"), stderr=subprocess.STDOUT)

expected = [f"results/{{t}}/{{m}}__seed{{s}}.json" for jobs in GPU_JOBS.values() for ms, ss in jobs
            for m in ms.split(",") for s in ss.split(",") for t in TASKS.split(",")]
expected += [f"results/{{t}}/TF-IDF__seed0.json" for t in TASKS.split(",")] if RUN_TFIDF else []
t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(600)
    print(f"[{{(time.time() - t0) / 3600:.1f}} h] {{sum(os.path.exists(f) for f in expected)}}/{{len(expected)}} rulări gata", flush=True)
    for name in procs:
        last = [l for l in open(f"logs/{{name}}.log", encoding="utf-8", errors="replace").read().splitlines()
                if l.startswith(("[gata]", "[fp32]", "[tfidf]", "Traceback"))]
        if last:
            print(f"   {{name}}: {{last[-1][:170]}}", flush=True)
missing = [f for f in expected if not os.path.exists(f)]
print("coduri de ieșire:", {{k: p.returncode for k, p in procs.items()}}, "| rulări lipsă:", len(missing))
for name in procs:
    log = open(f"logs/{{name}}.log", encoding="utf-8", errors="replace").read()
    if "Traceback" in log:
        print(f"--- {{name}}: eroare; ultimele linii din logs/{{name}}.log:")
        print("\\n".join(log.splitlines()[-30:]))
"""

AGGREGATE = """
# 4. Tabele + teste pe perechi (față de Base-Ro; SPP-Ro-MT față de Base-Ro-rewarm) și arhiva pentru descărcare
import subprocess, sys, shutil
r = subprocess.run([sys.executable, "finetune_downstream.py", "--aggregate", "results"], capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-3000:], r.stderr[-3000:])
    raise SystemExit("agregarea a eșuat (mesajul de mai sus)")
from IPython.display import Markdown, display
display(Markdown(open("results/summary.md", encoding="utf-8").read()))
shutil.make_archive("results", "zip", ".", "results")
print("results.zip gata (tab-ul Output)")
"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def build(name: str, v: dict) -> Path:
    cells = [
        md(v["intro"]),
        code("""
# 1. Biblioteci (transformers >= 5.17: modelele SPP-Ro sunt salvate în formatul v5) și GPU-urile
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=5.17", "huggingface_hub>=1.0", "scikit-learn", "scipy"], check=False)
import torch, transformers, huggingface_hub
print("torch", torch.__version__, "| transformers", transformers.__version__, "| huggingface_hub", huggingface_hub.__version__)
print("GPU:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
"""),
        code(RESUME),
        code("%%writefile finetune_downstream.py\n" + SCRIPT),
        md("""
## Configurație și pornire

Fiecare GPU primește o listă de (modele, seed-uri), rulate una după alta; în fiecare, seed-urile sunt bucla exterioară,
deci o sesiune oprită la jumătate lasă seed-uri complete. Progresul se afișează la 10 minute; logurile complete sunt în `logs/`.
"""),
        code(LAUNCH.format(jobs=v["jobs"])),
        code(AGGREGATE),
        md("""
### Opțional: Gemma-3-270M ca referință externă de mărime apropiată

Modelul e *gated*: acceptă licența pe pagina `google/gemma-3-270m` de pe Hugging Face, creează un token *Read*, pune-l în
Kaggle la *Add-ons → Secrets* cu numele `HF_TOKEN`, apoi rulează celula de mai jos **înainte** de celula 3 și adaugă
`("Gemma-3-270M", "0,1,2")` într-o listă din `GPU_JOBS`. (În fp16 poate da valori ne-finite; scriptul reface atunci rularea în fp32.)
"""),
        code("""
# from kaggle_secrets import UserSecretsClient
# os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
"""),
    ]
    nb = {"cells": cells,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"},
                       "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isInternetEnabled": True, "isGpuEnabled": True,
                                  "language": "python", "sourceType": "notebook"}},
          "nbformat": 4, "nbformat_minor": 5}
    out = KDIR / name
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    for name, v in VARIANTS.items():
        print("scris", build(name, v))
