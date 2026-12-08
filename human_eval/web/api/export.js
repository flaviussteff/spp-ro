// GET /api/export?key=<ADMIN_KEY>                 all answers, CSV (same columns as the files of the offline page, plus 3)
// GET /api/export?key=<ADMIN_KEY>&format=json     the same rows as JSON
// GET /api/export?key=<ADMIN_KEY>&format=sessions one row per evaluator: started, finished, items done
// ADMIN_KEY is an environment variable you set in Vercel (Settings → Environment Variables).
import { timingSafeEqual } from 'node:crypto';
import { sql, ensureSchema } from './_db.js';

const COLS = ['evaluator', 'item', 'ordine', 'raspuns', 'sigur', 'timp_secunde', 'mentiuni', 'data_ora', 'session_id', 'bench', 'terminat'];

function keyOk(given) {
  const want = process.env.ADMIN_KEY;
  if (!want || typeof given !== 'string') return false;
  const a = Buffer.from(given), b = Buffer.from(want);
  return a.length === b.length && timingSafeEqual(a, b);
}
function csvCell(v) {
  v = v == null ? '' : String(v);
  return /[",\r\n]/.test(v) || /^\s|\s$/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  if (!process.env.ADMIN_KEY) return res.status(503).send('Setați variabila ADMIN_KEY în Vercel, apoi faceți redeploy.');
  if (!keyOk(req.query.key)) return res.status(401).send('Cheie greșită.');
  if (!sql) return res.status(503).send('Baza de date nu e conectată (lipsește DATABASE_URL).');

  await ensureSchema();
  if (req.query.format === 'sessions') {
    const rows = await sql`
      select s.evaluator, s.session_id, s.bench, s.started_at, s.finished_at, count(a.item)::int as itemi, s.updated_at
      from sessions s left join answers a using (session_id)
      group by s.session_id order by s.created_at`;
    return res.status(200).json(rows);
  }

  const rows = await sql`
    select s.evaluator, a.item, a.ordine, a.raspuns, a.sigur, a.timp_ms, a.mentiuni, a.data_ora, a.session_id, s.bench, s.finished_at
    from answers a join sessions s using (session_id)
    order by s.created_at, a.session_id, a.item`;
  const out = rows.map(r => ({
    evaluator: r.evaluator, item: r.item, ordine: r.ordine, raspuns: r.raspuns.trim(), sigur: r.sigur ? 'da' : 'nu',
    timp_secunde: (r.timp_ms / 1000).toFixed(1), mentiuni: r.mentiuni, data_ora: r.data_ora,
    session_id: r.session_id, bench: r.bench, terminat: r.finished_at ? 'da' : 'nu',
  }));
  if (req.query.format === 'json') return res.status(200).json(out);

  const text = '﻿' + [COLS.join(','), ...out.map(r => COLS.map(c => csvCell(r[c])).join(','))].join('\r\n') + '\r\n';
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="raspunsuri_toti.csv"');
  return res.status(200).send(text);
}
