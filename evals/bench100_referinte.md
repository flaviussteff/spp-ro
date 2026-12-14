# Benchmark-ul de 100 de itemi: modelele noastre și modele de referință

Generat de `src/eval_bench100_ref.py` pe 2026-12-11 21:37; benchmark versiunea f8b312d5bd. Fiecare variantă e scrisă în item (situația urmată direct de variantă) și modelul alege textul cel mai probabil dintre cele 4. Șansă: 25%.

Modelele care citesc de la stânga la dreapta (ale noastre, Qwen) primesc probabilitatea textului. BERT-Ro și RoBERT citesc textul în ambele direcții și nu au o astfel de probabilitate; la ele se folosește pseudo-probabilitatea: fiecare token e ascuns pe rând și se adună probabilitatea cu care modelul îl ghicește.

| Model | Tip | Parametri | Corecte (din 100) | IC 95% | p față de șansă (Holm) | p față de Base-Ro (Holm) | Alege cea mai scurtă |
|---|---|---:|---:|---|---|---|---:|
| Base-Ro | al nostru | 88M | 33 | 24–42% | 0.082 (0.82) | referință | 53% |
| SPP-Ro | al nostru | 88M | 31 | 22–40% | 0.17 (1.00) | – | 54% |
| Filtered-Ro | al nostru | 88M | 34 | 25–43% | 0.049 (0.54) | – | 51% |
| Base-Ro-rewarm | al nostru | 88M | 32 | 23–41% | 0.11 (0.96) | – | 54% |
| SPP-Ro-MT | al nostru | 88M | 32 | 23–41% | 0.11 (0.96) | – | 56% |
| Qwen2.5-0.5B | decodor | 494M | 37 | 28–46% | 0.008 (0.092) | 0.48 (1.00) | 45% |
| Qwen2.5-1.5B | decodor | 1544M | 24 | 16–33% | 0.91 (1.00) | 0.035 (0.24) | 48% |
| Qwen2.5-3B | decodor | 3086M | 30 | 21–39% | 0.25 (1.00) | 0.63 (1.00) | 41% |
| BERT-Ro | encoder | 124M | 22 | 14–30% | 0.56 (1.00) | 0.035 (0.24) | 29% |
| RoBERT-small | encoder | 19M | 28 | 19–37% | 0.49 (1.00) | 0.42 (1.00) | 31% |
| RoBERT-base | encoder | 115M | 25 | 17–34% | 1.00 (1.00) | 0.20 (0.80) | 28% |
| RoBERT-large | encoder | 343M | 24 | 16–33% | 0.91 (1.00) | 0.11 (0.54) | 27% |

p față de șansă: testul binomial exact față de 25%, corectat Holm pe toate rândurile. p față de Base-Ro: testul McNemar exact pe aceiași itemi, corectat Holm pe modelele de referință. „Alege cea mai scurtă”: cât de des varianta aleasă e cea cu cei mai puțini tokeni (25% dacă lungimea n-ar conta; varianta corectă e cea mai scurtă în 22 itemi).

Probabilitățile fiecărei variante: `evals/bench100_referinte_probabilitati.csv` (conține cheia).
