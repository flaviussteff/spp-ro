# Benchmark-ul de 100 de itemi: rezultatele modelelor

Generat de `src/eval_bench100.py` pe 2026-12-11 21:49. Benchmark: `benchmark spp 100 items (fara 2.1).docx`, versiunea f8b312d5bd (aceeași cu pagina evaluatorilor); 100 itemi, 4 variante, una corectă. Șansă: 25%.

## Cum se calculează

1. Fiecare variantă e scrisă în item: situația, urmată direct de variantă (`evals/benchmark spp 100 items - variante complete.docx`, 400 de texte).
2. Modelul primește fiecare text întreg și i se calculează probabilitatea. Probabilitatea ca modelul să aleagă varianta X = probabilitatea textului X împărțită la suma celor 4.
3. Răspunsul modelului = varianta cea mai probabilă. Rezultatul = procentul de itemi la care aceasta e varianta corectă.

## Rezultate

| Model | Itemi corecți (din 100) | Interval de încredere 95% | p față de șansă (corectat Holm) | p față de referință |
|---|---:|---|---:|---|
| Base-Ro | 33 | 24–42% | 0.082 (0.33) | referință |
| SPP-Ro | 31 | 22–40% | 0.17 (0.33) | 0.69 (față de Base-Ro; corectat Holm 1.00) |
| Filtered-Ro | 34 | 25–43% | 0.049 (0.24) | 1.00 (față de Base-Ro; corectat Holm 1.00) |
| Base-Ro-rewarm | 32 | 23–41% | 0.11 (0.33) | 1.00 (față de Base-Ro; corectat Holm 1.00) |
| SPP-Ro-MT | 32 | 23–41% | 0.11 (0.33) | 1.00 (față de Base-Ro-rewarm; corectat Holm 1.00) |

p față de șansă: testul binomial exact față de 25%; între paranteze, corectat Holm pentru cele 5 modele. p față de referință: testul McNemar exact pe aceiași itemi (SPP-Ro, Filtered-Ro și Base-Ro-rewarm față de Base-Ro; SPP-Ro-MT față de Base-Ro-rewarm); corecția Holm e pe toate cele 4 comparații.

## Lungimea variantelor

Probabilitatea unui text scade cu fiecare token în plus, așa că variantele mai scurte sunt favorizate.

- Varianta corectă e cea mai scurtă în 22 itemi și cea mai lungă în 24; lungimea medie: 32.0 tokeni varianta corectă, 32.1 variantele greșite.
- Modelele aleg varianta cea mai scurtă în 51–56% din itemi (25% dacă lungimea n-ar conta).
- Varianta aleasă primește în medie 95–98% din probabilitatea celor 4 texte.

## Fișiere

- `evals/benchmark spp 100 items - variante complete.docx` și `data/eval/bench100_variante.jsonl`: variantele complete (fără cheie).
- `evals/bench100_per_item.md`: pentru fiecare item, probabilitatea fiecărei variante la fiecare model (conține cheia).
- `evals/bench100_probabilitati.csv`: aceleași cifre pentru Excel, cu log-probabilitatea și lungimea fiecărei variante (conține cheia).
- `evals/bench100_report.json`: tot, inclusiv rezultatele pe articol și pe bandă; `evals/thesis_bench100_table.tex`: tabelul pentru teză.
- `data/eval/bench100_key.json`: cheia și potrivirea fiecărui item cu itemul original.
