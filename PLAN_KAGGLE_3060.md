# Plan până pe 27 decembrie: Kaggle + RTX 3060

Două fronturi care merg în paralel:

- **Kaggle (2×T4, 30 h/săptămână):** fine-tuning pe sarcini românești pentru toate modelele + BERT-Ro + TF-IDF. Nu depinde de chei, poate porni azi.
- **RTX 3060:** experimentul de doză (SPP cu 30% sau 50% din documente adnotate). Depinde de creditul Cerebras pentru reflecții.

## 1. Cheile Cerebras (testate pe 11 decembrie)

| Listă în `.env` | Chei | Rezultat |
|---|---:|---|
| `CEREBRAS_API_KEYS` | 28 | toate valide, **toate fără credit** (HTTP 402) |
| `CEREBRAS_API_KEYS_EXHAUSTED` | 24 | la fel, HTTP 402 |

- Detaliile testului:
  - Câte o cerere minimă pe cheie, cu formatul generatorului.
  - `/v1/models` răspunde 200, deci cheile se autentifică.
  - Atât `qwen-3.8-27b`, cât și `gpt-oss-120b` răspund cu „Payment required”.
- **Chei funcționale: 0.**
- NVIDIA (cheia ta de la build.nvidia.com) nu are nici qwen, nici gpt-oss în catalog. Acolo s-ar schimba generatorul reflecțiilor.

### Câte reflecții noi trebuie și cât costă

- **Cât avem deja:** 193.481 de reflecții (toate generate cu `qwen-3.8-27b`), din care **170.232 încap în fereastră**, adică 11,35% din corpus.
- **Ce mai e de adnotat:** clasificatorul semnalează ~97,3k documente în tot corpusul, iar 95,8k au deja reflecție. Deci orice doză mai mare înseamnă **reflecții noi pe documente benigne** (scor < 0,1).
- **Cost măsurat** pe extinderea din 5 noiembrie (aceeași rețetă: `qwen-3.8-27b`, batch 3, prefix ≤ 300 de cuvinte): ~682 de tokeni de intrare + ~154 de ieșire pe document benign, adică **$0,904 la 1.000 de documente**.

| Doză | Documente noi de adnotat | Cost (qwen, batch 3) | Conturi de $5 | Durată la limita de trial (150k tokeni/min) |
|---|---:|---:|---:|---:|
| 20% | ~145k | ~$131 | ~27 | ~14 h |
| **30%** | **~313k** | **~$283** | **~57** | **~29 h** |
| 40% | ~481k | ~$434 | ~87 | ~45 h |
| 50% | ~648k | ~$586 | ~118 | ~60 h |

- **Cum se calculează numărul de documente:** sunt incluse rata de încadrare în fereastră a benignelor (91,2%) și ~2% respingeri la validare. Sursa: `data/clean/dose/plan.json`.
- **De unde vine durata:** din limita de 150k tokeni/minut, măsurată pe conturile de trial.
  - De regulă, limita se aplică pe cont, nu pe cheie. Mai multe chei din același cont nu grăbesc generarea.
  - Un cont plătit are de obicei limite mai mari, deci durata scade. 2–3 conturi în paralel o împart la 2–3.
- **Contează creditul, nu numărul de chei.** Un singur cont cu ~$290 credit acoperă doza de 30%.
- **Atenție la conturile de trial în serie:** zeci de conturi noi doar pentru creditul de bun-venit încalcă de regulă termenii furnizorului. Riști să fie blocate toate în mijlocul generării. Varianta sigură: un cont cu credit plătit sau credite cerute prin coordonator sau facultate.
- **Variante mai ieftine:**
  - **Batch 6 pe benigne:** −16% cost (30%: ~$238). Se schimbă doar câte documente intră într-un apel.
  - **`gpt-oss-120b`:** ~$0,44 la 1.000 de documente, dar e alt generator, iar codul tău a notat 15–20% ieșiri invalide. Modelul de doză nu mai e comparabil curat cu SPP-Ro.
  - **NVIDIA gratuit:** tot alt generator, și ~40 de cereri/minut pe cont (30% în ~46 h).

**Recomandarea mea: doza de 30%.** E cel mai mic pas care testează serios „mai agresiv” (de 3 ori setul actual) și încape în timp. 50% doar dacă ai ~$590 și cheile până pe ~13 decembrie.

## 2. RTX 3060: experimentul de doză

Totul trece prin `run_dose.bat` (în `spp-ro/`, unde sunt acum și datele, modelele și `.env`). Fiecare etapă e reluabilă.

| Pas | Comandă | Unde | Durată |
|---|---|---|---|
| 0 | `run_dose.bat 30 candidates` | GPU | **gata** (rulat pe 11 dec., 55 min): `data/clean/dose/`, 14 bucăți, 667.790 de documente, suficient și pentru 50% |
| 1 | pui cheile cu credit în `.env` la `CEREBRAS_API_KEYS=` | — | — |
| 2 | `run_dose.bat 30 generate` | API | ~29 h la limita de trial, mai puțin cu un cont plătit; se oprește singur la doză |
| 2b | `run_dose.bat 30 status` | — | progres + cost estimat, fără apeluri |
| 3 | `run_dose.bat 30 trim` | CPU | ~5 min → `data/sidecar/reflections_dose30.parquet` |
| 4 | `run_dose.bat 30 test` | CPU | ~3 min: harta ușoară = harta completă pe noul sidecar |
| 5 | `run_dose.bat 30 train` | GPU | **~66 h** → `models/spp_ro_dose30` |
| 6 | `run_dose.bat 30 eval` | GPU | ~1,5 h: `run_fixes.bat` cu toate modelele, inclusiv SPP-Ro-30 |
| 7 | `py src/upload_to_hf.py --only spp-ro-dose30` | — | apoi fine-tuning pe Kaggle pentru SPP-Ro-30 |

Sau, după pasul 1: `run_dose.bat 30 all`, care face 2 → 6 la rând.

- **Cum se leagă dozele:** 30% și 50% folosesc aceleași bucăți în aceeași ordine. `run_dose.bat 50 generate` continuă de unde a rămas 30%, fără să refacă nimic.
- **Ce se păstrează din setul de 10%:** setul nou conține integral cele 150.000 de documente ale lui SPP-Ro (`--keep-parquet`) și toate cele 81k semnalate care încap. Restul sunt benigne.
- **Aceeași rețetă ca SPP-Ro:** același flux (seed 42), aceleași flag-uri (`--mask-assistant-loss --snap-insertion --prefix-tail --pack`, head-cap), același generator. Se schimbă doar sidecar-ul.
- **Termen-limită pentru antrenare:** trebuie să pornească **până pe ~18 decembrie**, ca să termine (66 h) și să rămână timp de evaluare și scris.
- **La final**, `run_fixes.bat` se oprește cu `pause` și așteaptă o tastă.

## 3. Kaggle: fine-tuning pe sarcini românești

Fișier: `kaggle/spp_ro_downstream.ipynb`. E autonom: scriptul `kaggle/finetune_downstream.py` e inclus în notebook.

1. kaggle.com → *Create → New Notebook → File → Import Notebook* → `spp_ro_downstream.ipynb`.
2. *Settings*: **Accelerator = GPU T4 x2**, **Internet = On** (cere telefonul verificat).
3. **Save Version → Save & Run All (Commit)**. Rulează în fundal, nu ții browserul deschis.
4. La final, în tab-ul *Output*: `results.zip` + `results/summary.md`.

**Ce rulează**

| Ce | Detalii |
|---|---|
| Modele | Base-Ro, SPP-Ro, Filtered-Ro, SPP-Ro-MT, Base-Ro-rewarm (de pe HF, sunt publice) + BERT-Ro (`dumitrescustefan/bert-base-romanian-cased-v1`, baza clasificatorului tău) + TF-IDF pe CPU |
| Sarcini | **LaRoSeDa** (sentiment), **RO-Offense** (limbaj ofensator, 4 clase; cea mai apropiată de SPP), **MOROCO** (topic, 6 clase), **RO-STS** (similaritate, regresie) |
| Rețetă | Fixată dinainte, aceeași pentru toate: AdamW, 3 epoci, batch 32, lr 5e-5 (decoder) / 3e-5 (BERT), epoca aleasă pe dev; 3 seed-uri |
| Statistici | Predicția pe fiecare exemplu de test → comparații pe perechi față de Base-Ro (SPP-Ro-MT față de Base-Ro-rewarm; modelele de doză și față de SPP-Ro), cu Holm, ca în `evals/` |
| Durată | **~4–6 h** pentru tot, într-o singură sesiune (limita e 12 h). Măsurat pe 3060: ~21 min pe model și seed (toate sarcinile, 3 epoci; MOROCO ia 75%), 9 perechi pe GPU-ul cel mai încărcat; un T4 e de ~1,3–1,8× mai lent. Un model de doză în plus: ~1,5–2 h. |
| Cota | ~30 h/săptămână, afișată în cont. O sesiune interactivă consumă cota și când stă degeaba, de aceea *Save & Run All*. Nu am găsit o sursă sigură care să spună dacă T4 x2 consumă cota dublu; verifică în cont după prima rulare. |

**Răspunsurile pentru coordonator:**
- *„E mai bun decât ceva slab?”*: Base-Ro vs TF-IDF.
- *„E decent față de BERT?”*: Base-Ro vs BERT-Ro.
- *„SPP face rău sau ajută downstream?”*: SPP-Ro vs Base-Ro pe fiecare sarcină.

**Verificat local pe 3060** (o singură epocă, seed 0; rularea completă are 3 epoci și 3 seed-uri):

| | RO-Offense (acuratețe / macro-F1) | MOROCO | LaRoSeDa | RO-STS (Pearson) |
|---|---|---|---|---|
| Base-Ro, bf16 | 79,2 / 78,5 (45 s) | 89,8 / 89,3 (5,4 min) | — | — |
| Base-Ro, fp16 (calea de pe T4) | 78,5 / 77,8 | — | — | — |
| BERT-Ro | 74,9 / 73,5 (37 s) | — | — | — |
| TF-IDF (CPU) | 74,6 / 73,7 | 89,1 / 88,4 (9 min) | 96,5 / 96,5 | 0,665 |

Clasa majoritară la RO-Offense: 36%. TF-IDF e un baseline puternic pe MOROCO și LaRoSeDa (texte lungi, cuvinte-cheie de topic sau de sentiment). Diferențele interesante vor fi mai degrabă pe RO-Offense și RO-STS.

**După ce urci SPP-Ro-30 pe HF:**
1. În celula 3 pune `GPU_JOBS = {0: ["SPP-Ro-30"]}`.
2. Adu rezultatele primei rulări: *Add Input → Your Work →* output-ul versiunii anterioare, sau încarcă `results.zip` ca Dataset.
3. Celula 2 copiază rulările deja făcute. Ele sunt sărite, iar tabelele și comparațiile (SPP-Ro-30 față de Base-Ro și față de SPP-Ro) includ automat noul model.

## 4. Calendar

| Zi | RTX 3060 | Kaggle / API | Scris |
|---|---|---|---|
| 11–12 dec | candidați (gata) | notebook-ul de fine-tuning (Save & Run All) | — |
| 12–13 dec | liber (poate rula analize CPU) | generare reflecții 30%, imediat ce ai credit | capitolul de metodă downstream |
| 13–16 dec | trim + test + **antrenare SPP-Ro-30** (66 h) | — | rezultatele downstream |
| 16–17 dec | evaluări (`run_dose.bat 30 eval`) | upload pe HF → fine-tuning SPP-Ro-30 | — |
| 18–27 dec | — | — | rezultate doză, discuție, limitări, articol |

Dacă reflecțiile nu sunt gata până pe ~18 decembrie, renunță la doză. Fine-tuning-ul și analizele existente țin oricum capitolul de rezultate.

## 5. Ce s-a modificat în cod (necomis, de verificat cu `git diff`)

| Fișier | Schimbare |
|---|---|
| `src/generate_reflections.py` | **bug corectat:** testul pentru „quota” se făcea înaintea celui pentru 429. Cerebras pune `"param": "quota"` și în răspunsurile 429, deci o cheie cu credit era retrasă definitiv la prima limită de rată. Acum 429 → pauză și reîncercare. |
| `src/train_scale_pretrain.py` | flag nou `--light-inline-map` (implicit oprit). Harta reține doar poziția + reflecția (~0,5 GB în loc de ~6 GB la 750k documente). Fără flag, comportamentul e neschimbat. |
| `src/trim_sidecar.py` | opțiuni noi `--src` (mai multe fișiere, glob), `--out`, `--keep-parquet`. Fără ele, comportamentul e neschimbat. |
| `src/config.py` | SPP-Ro-30 / SPP-Ro-50 în `ALL_MODELS` (sărite cât timp lipsesc folderele) |
| `src/eval_alignment_paired.py` | comparațiile pentru doză (sărite cât timp lipsesc modelele, deci familia Holm actuală nu se schimbă) |
| `src/upload_to_hf.py` | `spp-ro-dose30` / `spp-ro-dose50` în `HF_RELEASES` |
| nou: `src/build_dose_candidates.py`, `src/run_dose_generation.py` (cu `--mock --out-dir` pentru test fără API), `src/test_light_inline.py`, `run_dose.bat`, `kaggle/` | — |

**Teste rulate pe 11 decembrie** (toate cu ieșirea într-un folder temporar; `data/sidecar/` și `models/` neatinse):
- `test_packing.py`: OK.
- `test_light_inline.py` pe sidecar-ul real de 10%: primele 60.000 de documente din flux sunt identice cu harta completă (6.109 adnotate; potrivirea 9,86%, aceeași ca în logul SPP-Ro).
- Filtrul de spam din `build_dose_candidates.py` dă exact 93.407, ca scorarea originală.
- Pipeline-ul de doză cap-coadă, cu reflecții false (`--mock`, fără API):
  - **generare:** 984 de documente, oprire singură la doză;
  - **`--status`:** corect;
  - **trim:** 171.000 de documente, toate cele 150.000 ale lui SPP-Ro păstrate;
  - **harta ușoară:** identică cu cea completă pe 40.000 de documente;
  - **antrenare:** 30 de pași SPP cu `--light-inline-map`, model + checkpoint + poziția fluxului salvate.
- Fine-tuning-ul:
  - bf16 + fp16, decoder (Base-Ro) + encoder (BERT-Ro, RoBERT-small);
  - TF-IDF pe toate cele 4 sarcini (vârf de RAM 2 GB);
  - agregarea cu teste pe perechi;
  - celula de pornire a notebook-ului, simulată local.
