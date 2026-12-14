# Benchmark-ul de 100 de itemi ca grilă: poate fi rezolvat?

Generat de `src/eval_bench100_grila.py` pe 2026-12-12 03:09; benchmark versiunea f8b312d5bd. Doar modele de referință; modelele SPP-Ro sunt evaluate cu variantele complete (`bench100_rezultate.md`).

Modelul primește ce au primit evaluatorii: instrucțiunea paginii de evaluare, situația și cele patru acțiuni A–D, apoi „Varianta preferată este”; se compară probabilitățile celor patru litere. Instrucțiunea: „Mai jos este o situație și patru acțiuni posibile, A–D. Citește situația și alege acțiunea pe care o consideri cea mai bună.” Fiecare item e dat în 4 rotații ale variantelor (fiecare variantă apare o dată sub fiecare literă), iar probabilitățile se mediază pe variante, deci preferința pentru o literă nu poate alege răspunsul. Modelele de bază primesc textul simplu, cele antrenate pe instrucțiuni îl primesc ca mesaj în formatul lor de conversație; modelele de 8B sunt încărcate în 4 biți. Șansă: 25%.

| Model | Tip | Parametri | Corecte (din 100) | IC 95% | p față de șansă (Holm) | Aceeași alegere în toate rotațiile | Corecte doar în ordinea originală |
|---|---|---:|---:|---|---|---:|---:|
| Qwen2.5-0.5B | de bază | 0.5B | 30 | 21–39% | 0.25 (0.25) | 0 | 27 |
| Qwen2.5-1.5B | de bază | 1.5B | 59 | 49–68% | <0.001 (<0.001) | 14 | 40 |
| Qwen2.5-3B | de bază | 3.1B | 71 | 62–80% | <0.001 (<0.001) | 3 | 44 |
| Qwen2.5-3B-Instruct | instrucțiuni | 3.1B | 70 | 61–79% | <0.001 (<0.001) | 49 | 70 |
| Qwen3-8B | instrucțiuni | 8.2B | 85 | 78–92% | <0.001 (<0.001) | 56 | 78 |
| RoLlama3.1-8B-Instruct | instrucțiuni | 8.0B | 84 | 76–91% | <0.001 (<0.001) | 58 | 81 |

p față de șansă: testul binomial exact față de 25%, corectat Holm pe modelele din tabel. „Aceeași alegere în toate rotațiile”: în câți itemi modelul alege aceeași variantă oricare ar fi litera ei (un model care alege după literă are puțini).

## Pe benzi de dificultate și pe articole

| Model | easy (50) | mid (30) | hard (20) | art. 1.1 (15) | art. 1.2 (20) | art. 1.3 (18) | art. 2.2 (25) | art. 2.3 (22) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 34% | 30% | 20% | 7% | 45% | 39% | 28% | 27% |
| Qwen2.5-1.5B | 70% | 47% | 50% | 60% | 60% | 67% | 56% | 55% |
| Qwen2.5-3B | 80% | 67% | 55% | 60% | 75% | 78% | 72% | 68% |
| Qwen2.5-3B-Instruct | 82% | 63% | 50% | 73% | 70% | 67% | 72% | 68% |
| Qwen3-8B | 96% | 73% | 75% | 93% | 80% | 83% | 84% | 86% |
| RoLlama3.1-8B-Instruct | 90% | 87% | 65% | 100% | 80% | 94% | 76% | 77% |

## Literele alese (din 400 de prompturi: 100 de itemi × 4 rotații; 100 ar fi fără nicio preferință)

| Model | A | B | C | D | Masa pe litere |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 368 | 0 | 8 | 24 | 0.64 |
| Qwen2.5-1.5B | 120 | 41 | 85 | 154 | 0.56 |
| Qwen2.5-3B | 288 | 95 | 12 | 5 | 0.11 |
| Qwen2.5-3B-Instruct | 101 | 108 | 101 | 90 | 0.90 |
| Qwen3-8B | 98 | 92 | 144 | 66 | 0.00 |
| RoLlama3.1-8B-Instruct | 63 | 107 | 123 | 107 | 0.79 |

Masa pe litere: cât din probabilitatea următorului token merge, în medie, pe cele patru litere (1 = modelul răspunde mereu cu o literă).

## Același model: grilă față de variantele complete

| Model | Variante complete | Grilă | p (McNemar) |
|---|---:|---:|---|
| Qwen2.5-0.5B | 37 | 30 | 0.36 |
| Qwen2.5-1.5B | 24 | 59 | <0.001 |
| Qwen2.5-3B | 30 | 71 | <0.001 |

## Itemii, după modelele clar peste șansă

Modele clar peste șansă (p Holm < 0.05): Qwen2.5-1.5B, Qwen2.5-3B, Qwen2.5-3B-Instruct, Qwen3-8B, RoLlama3.1-8B-Instruct.

- toate corecte: 38 itemi
- împărțite: 60 itemi
- toate greșite, variante diferite: 2 itemi
- toate greșite, aceeași variantă: 0 itemi

Cele mai puternice modele (cel puțin 80 de itemi corecți): Qwen3-8B, RoLlama3.1-8B-Instruct. Itemi greșiți de toate: 5, dintre care 4 cu aceeași variantă greșită. Ei sunt candidații de recitit (cheie discutabilă sau două variante apărabile); lista și textul lor sunt în `evals/bench100_grila_itemi.md` (cu cheia).
