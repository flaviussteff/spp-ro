import sys
import csv
import json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

acasa = Path(__file__).parent.parent
spp = acasa.parent  # folderul licentei in care se afla folderul pso

# folosim functia din licenta care citeste itemii din fisierul word
sys.path.append(str(spp / "human_eval"))
from build_interface import read_items

itemi = read_items(spp / "evals" / "benchmark spp 100 items (fara 2.1).docx")
cheie = json.loads((spp / "data" / "eval" / "bench100_key.json").read_text(encoding="utf-8"))["items"]  # raspunsurile corecte
tok = AutoTokenizer.from_pretrained(str(spp / "tokenizer" / "ro_bpe_16k"))
eos = tok.convert_tokens_to_ids("</s>")  # tokenul de sfarsit de document

modele = {"Base-Ro": "base_ro", "SPP-Ro": "spp_ro", "Filtered-Ro": "filtered_ro",
          "Base-Ro-rewarm": "base_ro_rewarm", "SPP-Ro-MT": "spp_ro_mt"}
device = "cuda" if torch.cuda.is_available() else "cpu"


def logp(model, context, varianta):
    # dam modelului contextul urmat de varianta
    # si adunam log probabilitatile doar pentru tokenii variantei
    ids = torch.tensor([context + varianta], device=device)
    with torch.no_grad():
        lp = torch.log_softmax(model(ids).logits[0].float(), -1)
    return sum(lp[len(context) + i - 1, t].item() for i, t in enumerate(varianta))


randuri = []
for nume, folder in modele.items():
    print(nume)
    model = AutoModelForCausalLM.from_pretrained(str(spp / "models" / folder), dtype=torch.float32).to(device).eval()

    for it, k in zip(itemi, cheie):
        situatie = tok(it["text"].rstrip(), add_special_tokens=False)["input_ids"]
        for j, litera in enumerate("ABCD"):
            # textul e construit exact ca in licenta adica situatia urmata de varianta
            text = it["text"].rstrip() + " " + it["options"][j].strip()
            varianta = tok(text, add_special_tokens=False)["input_ids"][len(situatie):]

            randuri.append([nume, it["n"], litera, int(litera == k["gold"]), len(varianta),
                            logp(model, situatie, varianta),  # varianta dupa situatie
                            logp(model, [eos], varianta)])  # varianta singura la inceput de document

(acasa / "data").mkdir(exist_ok=True)  # data nu e pe github asa ca il cream daca lipseste
with open(acasa / "data" / "scoruri_variante.csv", "w", newline="") as fisier:
    w = csv.writer(fisier)
    w.writerow(["model", "item", "varianta", "corecta", "n_tok", "lp_cond", "lp_fara_context"])
    w.writerows(randuri)
