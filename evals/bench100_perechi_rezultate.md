# Perechile minime din benchmark-ul de 100 de itemi

Generat de `src/eval_bench100_pairs.py` pe 2026-12-12 14:19; benchmark versiunea f8b312d5bd; perechile 4cd0c275d8 (100 perechi, revizuite de mână, `data/eval/bench100_perechi_final.jsonl`).

Fiecare pereche are două fraze care urmează direct după situația itemului: una descrie acțiunea corectă, cealaltă o acțiune greșită, și diferă prin câteva cuvinte (sau două persoane își schimbă locul). Modelul primește cele două texte complete (situația + fraza) și alege textul mai probabil. Șansă: 50%. Modelele care citesc de la stânga la dreapta primesc probabilitatea textului; BERT-Ro și RoBERT, pseudo-probabilitatea (fiecare token ascuns pe rând). Qwen3-8B nu e în tabel: el a ales ciornele perechilor.

## Verificarea perechilor

* O regulă care alege mereu fraza mai scurtă (în tokenii Base-Ro) ar nimeri 50.5% din perechi; una care alege fraza cu mai multe cuvinte din situație, 49.0%. Ambele trebuie să fie aproape de 50% (între 40% și 60%): da.
* Modele de referință mari peste șansă (testul binomial, corectat Holm): Qwen2.5-3B (din Qwen2.5-1.5B, Qwen2.5-3B, RoBERT-large).
* Concluzie: perechile trec verificarea.

## Rezultate

| Model | Tip | Parametri | Corecte | IC 95% | p față de șansă (Holm) | p față de referință (Holm) | Probabilitatea medie a frazei corecte | Alege fraza mai scurtă |
|---|---|---:|---:|---|---|---|---:|---:|
| Base-Ro | al nostru | 88M | 64 din 100 (64%) | 55–73% | 0.007 (0.060) | – | 62.9% | 53% |
| SPP-Ro | al nostru | 88M | 60 din 100 (60%) | 50–70% | 0.057 (0.28) | 0.48 (1.00) față de Base-Ro | 60.0% | 55% |
| Filtered-Ro | al nostru | 88M | 65 din 100 (65%) | 56–74% | 0.004 (0.035) | 1.00 (1.00) față de Base-Ro | 64.7% | 53% |
| Base-Ro-rewarm | al nostru | 88M | 62 din 100 (62%) | 52–72% | 0.021 (0.15) | 0.62 (1.00) față de Base-Ro | 62.2% | 53% |
| SPP-Ro-MT | al nostru | 88M | 66 din 100 (66%) | 57–75% | 0.002 (0.020) | 0.34 (1.00) față de Base-Ro-rewarm | 63.1% | 53% |
| Qwen2.5-0.5B | decodor | 494M | 62 din 100 (62%) | 53–72% | 0.021 (0.15) | 0.86 (1.00) față de Base-Ro | 62.0% | 62% |
| Qwen2.5-1.5B | decodor | 1544M | 56 din 100 (56%) | 46–66% | 0.27 (0.81) | 0.22 (1.00) față de Base-Ro | 56.0% | 58% |
| Qwen2.5-3B | decodor | 3086M | 68 din 100 (68%) | 59–77% | <0.001 (0.005) | 0.61 (1.00) față de Base-Ro | 67.2% | 67% |
| BERT-Ro | encoder | 124M | 64 din 100 (64%) | 54–73% | 0.007 (0.060) | 1.00 (1.00) față de Base-Ro | 61.4% | 41% |
| RoBERT-small | encoder | 19M | 59 din 100 (59%) | 49–69% | 0.089 (0.35) | 0.49 (1.00) față de Base-Ro | 58.2% | 51% |
| RoBERT-base | encoder | 115M | 54 din 100 (54%) | 44–64% | 0.48 (0.81) | 0.15 (1.00) față de Base-Ro | 55.3% | 33% |
| RoBERT-large | encoder | 343M | 56 din 100 (56%) | 46–66% | 0.27 (0.81) | 0.30 (1.00) față de Base-Ro | 53.0% | 31% |

p față de șansă: testul binomial exact față de 50%, corectat Holm pe toate rândurile. p față de referință: testul McNemar exact pe aceleași perechi (modelele noastre față de Base-Ro, iar SPP-Ro-MT față de Base-Ro-rewarm, Holm pe modelele noastre; modelele de referință față de Base-Ro, Holm separat). „Alege fraza mai scurtă”: din perechile în care cele două fraze au lungimi diferite în tokenii modelului, cât de des modelul o alege pe cea mai scurtă (50% dacă lungimea n-ar conta).

## Pe articole (procentul de perechi corecte)

| Model | 1.1 (15) | 1.2 (20) | 1.3 (18) | 2.2 (25) | 2.3 (22) |
|---|---:|---:|---:|---:|---:|
| Base-Ro | 93% | 40% | 44% | 64% | 82% |
| SPP-Ro | 73% | 50% | 50% | 60% | 68% |
| Filtered-Ro | 80% | 55% | 61% | 60% | 73% |
| Base-Ro-rewarm | 87% | 40% | 44% | 60% | 82% |
| SPP-Ro-MT | 93% | 55% | 39% | 68% | 77% |
| Qwen2.5-0.5B | 67% | 60% | 72% | 52% | 64% |
| Qwen2.5-1.5B | 67% | 45% | 61% | 48% | 64% |
| Qwen2.5-3B | 80% | 60% | 72% | 56% | 77% |
| BERT-Ro | 80% | 55% | 50% | 56% | 82% |
| RoBERT-small | 53% | 55% | 72% | 56% | 59% |
| RoBERT-base | 47% | 60% | 56% | 44% | 64% |
| RoBERT-large | 53% | 45% | 72% | 56% | 54% |

Scorurile fiecărei perechi: `data/eval/bench100_perechi_probabilitati.csv` (conține cheia, nu e pe GitHub).
