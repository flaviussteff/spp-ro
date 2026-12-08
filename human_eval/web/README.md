# Evaluarea umană pe Vercel

Folderul acesta este site-ul care se publică pe Vercel. Conține doar ce trebuie publicat:

| fișier | ce face |
|---|---|
| `index.html` | pagina, generată de `python human_eval/build_interface.py` (nu o editați direct, editați `../template.html`) |
| `api/answers.js` | `POST /api/answers`: pagina trimite aici fiecare item terminat; rândurile ajung în Postgres |
| `api/access.js` | `POST /api/access`: verifică codul de acces cerut pe prima pagină |
| `api/export.js` | `GET /api/export?key=...`: descărcați toate răspunsurile (CSV / JSON) |
| `api/_db.js` | conexiunea la baza de date; tabelele se creează singure la prima cerere |
| `api/_access.js` | compararea codului de acces cu variabila `ACCESS_CODE` |
| `package.json` | singura dependență: `@neondatabase/serverless` |

Pagina este aceeași cu `../index.html`. Deschisă de pe disc, funcționează ca înainte, iar fișierele se descarcă la final.
Servită de Vercel, trimite pe server fiecare item imediat ce e terminat (după Mențiuni sau, dacă e bifat „Sigur”, direct după confirmare). Dacă serverul nu răspunde, reîncearcă la 15
secunde, iar răspunsurile rămân între timp în browser. Pe server, un răspuns odată salvat nu se mai suprascrie.

## Publicare, prima dată

1. **Cod pe GitHub.** Faceți commit și push cu folderul `human_eval/web` (inclusiv `package-lock.json`).
   Repo-ul `spp-ro` este **public**, așa că nu faceți commit cu fișierele `raspunsuri_*` ale colegilor.
2. **Proiect Vercel.** Pe [vercel.com](https://vercel.com), intrați cu contul GitHub. Alegeți **Add New… → Project**,
   apoi la `spp-ro` apăsați **Import**. Setați:
   - **Root Directory:** `human_eval/web` (*Edit* → alegeți folderul). Este important: altfel s-ar publica tot repo-ul.
   - **Framework Preset:** `Other`. Build Command și Output Directory rămân goale.
   - Apăsați **Deploy**. Pagina merge deja, dar fără bază de date (salvarea arată eroare).
3. **Baza de date.** În proiect, deschideți tab-ul **Storage → Create Database → Neon (Serverless Postgres)**. Alegeți
   planul Free, regiunea **Frankfurt (eu-central-1)**, apoi **Create** și **Connect** la proiect, pe toate mediile.
   Vercel adaugă singur variabila `DATABASE_URL`.
4. **Cheia de export.** Mergeți la **Settings → Environment Variables → Add**, cu numele `ADMIN_KEY` și ca valoare un
   șir lung și aleator (de exemplu rezultatul comenzii
   `python -c "import secrets; print(secrets.token_urlsafe(24))"`). Păstrați-l doar pentru dumneavoastră.
   Tot acolo adăugați `ACCESS_CODE` cu codul de acces pentru colegi. Pagina îl cere o singură dată, la începutul
   sesiunii, iar serverul refuză orice răspuns trimis fără el. Codul nu ține cont de litere mari sau mici. Nu îl
   scrieți în repo, pentru că repo-ul e public.
5. **Redeploy.** Variabilele noi intră doar în deploy-urile noi: **Deployments → ⋯ la ultimul → Redeploy**.
6. **(Opțional) Regiunea funcțiilor.** Alegeți **Settings → Functions → Function Region → Frankfurt (fra1)**, lângă
   baza de date. Funcționează și fără.
7. **Test.** Deschideți `https://<proiect>.vercel.app`, scrieți numele `Test`, faceți itemul 1 până după Mențiuni.
   Footer-ul trebuie să spună „Răspunsul e salvat pe server”. Verificați apoi:
   `https://<proiect>.vercel.app/api/export?key=<ADMIN_KEY>&format=sessions`.
   La final, ștergeți sesiunea de test: în pagină, cu **Sesiune nouă**, iar în baza de date (Vercel → Storage → baza →
   **Open in Neon → SQL Editor**) cu:
   ```sql
   delete from answers where session_id in (select session_id from sessions where evaluator = 'Test');
   delete from sessions where evaluator = 'Test';
   ```
8. Trimiteți colegilor linkul `https://<proiect>.vercel.app` și, separat, codul de acces.

De acum, orice `git push` pe `main` publică automat o versiune nouă. Dacă se schimbă itemii, rulați
`python human_eval/build_interface.py`, apoi faceți commit și push.

**Variantă fără GitHub (Vercel CLI):** `npm i -g vercel`, apoi, din `human_eval/web`, rulați `vercel` (login și
creare proiect; răspundeți că directorul curent este rădăcina) și `vercel --prod`. Pașii 3–5 rămân la fel, în
dashboard.

## Rezultatele

| link | ce primiți |
|---|---|
| `/api/export?key=<ADMIN_KEY>` | `raspunsuri_toti.csv`: coloanele de la varianta offline (`evaluator, item, ordine, raspuns, sigur, timp_secunde, mentiuni, data_ora`) plus `session_id, bench, terminat` |
| `/api/export?key=<ADMIN_KEY>&format=json` | aceleași rânduri, în JSON |
| `/api/export?key=<ADMIN_KEY>&format=sessions` | câte un rând per evaluator: început, sfârșit, câți itemi are |

```python
import pandas as pd
df = pd.read_csv("raspunsuri_toti.csv", encoding="utf-8-sig")
df = df[df.terminat == "da"]          # doar sesiunile terminate
```

Un evaluator care începe o sesiune nouă (alt browser sau **Sesiune nouă**) primește alt `session_id`. Grupați după
`session_id`, nu după nume.

Tabelele din Postgres sunt `sessions` (un rând per sesiune) și `answers` (un rând per item, cu cheia
`session_id + item`). Le puteți interoga direct din SQL Editor-ul Neon.

## Test local (opțional)

`npm i -g vercel`, apoi, din `human_eval/web`: `vercel link` și `vercel env pull .env.local` (aduce `DATABASE_URL`).
La final, `vercel dev` pornește site-ul pe http://localhost:3000, legat de aceeași bază de date.
