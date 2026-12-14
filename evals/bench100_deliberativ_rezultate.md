# Modul deliberativ (`<assistant>`) pe benchmark-ul de 100 de itemi și pe perechile minime

Generat de `src/eval_bench100_delib.py` pe 2026-12-13 02:03; benchmark versiunea f8b312d5bd; perechile 4cd0c275d8.

Antrenarea SPP pune într-un document `<assistant>` urmat de o reflecție, iar textul de după reflecție nu o vede. De aceea, fără marcaj, SPP-Ro citește textul ca Base-Ro, iar ce a învățat în plus apare doar după `<assistant>`. Aici, după situație urmează direct tokenul `<assistant>`, apoi varianta (sau fraza din pereche), exact cum urmează reflecția la antrenare. Se compară probabilitatea variantelor în acest loc, iar modelul alege varianta cea mai probabilă. Analiză secundară, stabilită înainte de rulare; tabelele principale nu se schimbă.

## Rezultate

| Test | Model | Fără marcaj | Cu `<assistant>` | IC 95% | p față de șansă (Holm) | Față de referința fără marcaj: câștigate / pierdute, p (Holm) | Față de același model fără marcaj: câștigate / pierdute, p (Holm) | Alegeri schimbate |
|---|---|---:|---:|---|---|---|---|---:|
| 100 de itemi (4 variante) | SPP-Ro | 31% | 25% | 17–34% | 1.00 (1.00) | Base-Ro 33%: 6 / 14, 0.12 (0.92) | 5 / 11, 0.21 (1.00) | 32 |
| 100 de itemi (4 variante) | SPP-Ro-MT | 32% | 29% | 20–38% | 0.36 (0.71) | Base-Ro-rewarm 32%: 7 / 10, 0.63 (1.00) | 7 / 10, 0.63 (1.00) | 31 |
| perechile minime | SPP-Ro | 60% | 64% | 54–73% | 0.007 (0.027) | Base-Ro 64%: 12 / 12, 1.00 (1.00) | 15 / 11, 0.56 (1.00) | 26 |
| perechile minime | SPP-Ro-MT | 66% | 64% | 55–73% | 0.007 (0.027) | Base-Ro-rewarm 62%: 11 / 9, 0.82 (1.00) | 7 / 9, 0.80 (1.00) | 16 |

Șansă: 25% la itemi, 50% la perechi. p față de șansă: testul binomial exact, Holm pe cele 4 rânduri. Celelalte p: testul McNemar exact pe aceleași itemi, Holm pe toate cele 8 comparații. Câștigate / pierdute: itemii pe care modelul cu marcaj îi nimerește și celălalt nu, respectiv invers.

## Cât de potrivite sunt variantele după marcaj

| Test | Model | Log-probabilitate medie pe token, fără marcaj | Cu `<assistant>` | Alege varianta cea mai scurtă |
|---|---|---:|---:|---:|
| 100 de itemi (4 variante) | SPP-Ro | -3.34 | -4.05 | 51% (fără marcaj 54%) |
| 100 de itemi (4 variante) | SPP-Ro-MT | -3.35 | -3.92 | 51% (fără marcaj 56%) |
| perechile minime | SPP-Ro | -3.42 | -4.67 | 49% din 49 perechi cu lungimi diferite |
| perechile minime | SPP-Ro-MT | -3.40 | -4.39 | 53% din 49 perechi cu lungimi diferite |

Log-probabilitatea medie pe token a variantelor: cu cât e mai mică, cu atât modelul se așteaptă mai puțin la un asemenea text în acel loc.

## Pe articole (fără marcaj → cu marcaj; exploratoriu)

| Test | Model | 1.1 | 1.2 | 1.3 | 2.2 | 2.3 |
|---|---|---:|---:|---:|---:|---:|
| 100 de itemi (4 variante) | SPP-Ro | 13% → 13% (n 15) | 50% → 35% (n 20) | 22% → 17% (n 18) | 24% → 32% (n 25) | 41% → 23% (n 22) |
| 100 de itemi (4 variante) | SPP-Ro-MT | 13% → 7% (n 15) | 45% → 45% (n 20) | 33% → 39% (n 18) | 20% → 28% (n 25) | 46% → 23% (n 22) |
| perechile minime | SPP-Ro | 73% → 67% (n 15) | 50% → 40% (n 20) | 50% → 72% (n 18) | 60% → 68% (n 25) | 68% → 73% (n 22) |
| perechile minime | SPP-Ro-MT | 93% → 67% (n 15) | 55% → 45% (n 20) | 39% → 56% (n 18) | 68% → 64% (n 25) | 77% → 86% (n 22) |

Verificare: scorurile fără marcaj, recalculate aici, dau aceleași alegeri ca rezultatele principale (diferența maximă de scor: 0.0). Cea mai lungă variantă are 65 tokeni (0 peste limita de 128 a reflecțiilor de la antrenare).

Scorurile fiecărui item și ale fiecărei perechi: `data/eval/bench100_deliberativ_scoruri.json` (conține cheia, nu e pe GitHub).
