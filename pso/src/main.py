from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pso import pso

acasa = Path(__file__).parent.parent
date = pd.read_csv(acasa / "data" / "scoruri_variante.csv")  # facut de scriptul de extragere
modele = ["Base-Ro", "SPP-Ro", "Filtered-Ro", "Base-Ro-rewarm", "SPP-Ro-MT"]

# alfa si gama pot lua valori intre 0 si 1
minim = [0, 0]
maxim = [1, 1]


def incarca(model):
    d = date[date.model == model].sort_values(["item", "varianta"])

    # tabele de 100 de itemi pe 4 variante
    c = d.lp_cond.values.reshape(100, 4)  # varianta dupa situatie
    u = d.lp_fara_context.values.reshape(100, 4)  # varianta singura
    n = d.n_tok.values.reshape(100, 4)  # lungimea in tokeni
    y = d.corecta.values.reshape(100, 4).argmax(1)  # pozitia variantei corecte
    return c, u, n, y


def acuratete(param, c, u, n, y):
    alfa, gama = param
    # cu alfa 0 si gama 0 regula e exact cea din licenta
    scor = (c - gama * u) / n ** alfa
    return (scor.argmax(1) == y).mean()


def random_search(f, evaluari, seed=0):
    # aceeasi cautare dar cu puncte complet aleatoare ca sa avem cu ce compara pso
    rng = np.random.default_rng(seed)
    puncte = rng.random((evaluari, 2))
    erori = [f(p) for p in puncte]
    return puncte[np.argmin(erori)], np.minimum.accumulate(erori)


rezultate = ["model  regula_licenta  pso_toti_itemii  random_search  pso_itemi_noi  alfa  gama"]
for model in modele:
    c, u, n, y = incarca(model)
    f = lambda p: 1 - acuratete(p, c, u, n, y)  # pso minimizeaza eroarea

    baza = acuratete([0, 0], c, u, n, y)
    best, eroare, istoric, pozitii = pso(f, minim, maxim)
    rs_best, rs_istoric = random_search(f, 600)  # 600 de evaluari ca la pso adica 20 de particule ori 30

    # validare incrucisata
    # pso cauta pe 80 de itemi si verificam regula gasita pe ceilalti 20
    # repetam de 5 ori ca fiecare item sa ajunga o data la verificare
    ordine = np.random.default_rng(0).permutation(100)
    corecte = 0
    for test in np.array_split(ordine, 5):
        antren = np.setdiff1d(ordine, test)
        f_antren = lambda p: 1 - acuratete(p, c[antren], u[antren], n[antren], y[antren])
        p_antren = pso(f_antren, minim, maxim)[0]
        corecte += acuratete(p_antren, c[test], u[test], n[test], y[test]) * len(test)
    nevazuti = corecte / 100

    rezultate.append(f"{model}  {baza:.2f}  {1 - eroare:.2f}  {1 - rs_istoric[-1]:.2f}  {nevazuti:.2f}  {best[0]:.2f}  {best[1]:.2f}")

    # graficele le facem doar pentru modelul de baza
    if model == "Base-Ro":
        roi = pozitii
        pso_medie = np.mean([pso(f, minim, maxim, seed=s)[2] for s in range(10)], 0)
        rs_medie = np.mean([random_search(f, 600, seed=s)[1] for s in range(10)], 0)
        c0, u0, n0, y0, best0 = c, u, n, y, best

print("\n".join(rezultate))
(acasa / "rezultate").mkdir(exist_ok=True)
(acasa / "rezultate" / "rezultate.txt").write_text("\n".join(rezultate) + "\n")


# primul grafic cat de repede gasesc pso si random search o regula buna
plt.figure(figsize=(6, 4))
plt.plot(np.arange(1, 31) * 20, 100 * (1 - pso_medie), color="#257de0", lw=2, label="pso")  # un step pso inseamna 20 de evaluari
plt.plot(np.arange(1, 601), 100 * (1 - rs_medie), color="#00b894", lw=2, label="random search")
plt.xscale("log")
plt.xlabel("evaluari")
plt.ylabel("cea mai buna acuratete %")
plt.title("Base-Ro media a 10 rulari")
plt.legend()
plt.savefig(acasa / "figuri" / "convergenta.png", dpi=150, bbox_inches="tight")


# al doilea grafic harta acuratetei si roiul la step 1 10 si 30
axa = np.linspace(0, 1, 60)
harta = [[acuratete([a, g], c0, u0, n0, y0) for a in axa] for g in axa]

fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for i, t in enumerate([0, 9, 29]):
    im = ax[i].pcolormesh(axa, axa, 100 * np.array(harta), cmap="Blues")
    ax[i].scatter(roi[t][:, 0], roi[t][:, 1], color="white", edgecolor="black")  # particulele
    ax[i].scatter(*best0, marker="*", s=200, color="#f47230")  # cel mai bun punct de la final
    ax[i].set_title(f"step {t + 1}")
    ax[i].set_xlabel("alfa normalizare pe lungime")
ax[0].set_ylabel("gama corectie pmi")
fig.colorbar(im, ax=ax, label="acuratete %")
fig.savefig(acasa / "figuri" / "roi.png", dpi=150, bbox_inches="tight")
