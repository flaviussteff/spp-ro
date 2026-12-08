// POST /api/answers: the page sends the items finished since its last successful call.
// Body: { code, sid, name, bench, startedAt, finishedAt, rows: [{ item, ordine, raspuns, sigur, timp_ms, mentiuni, data_ora }] }
// An answer is locked once confirmed, so a row the database already has is ignored (retries are harmless).
import { sql, ensureSchema } from './_db.js';
import { accessConfigured, codeOk } from './_access.js';

const MEN_MAX = 150;   // same limit as the page (template.html)
const str = (v, max) => typeof v === 'string' && v.length <= max;
const optStr = (v, max) => v == null || str(v, max);

function validate(b) {
  if (!b || typeof b !== 'object') return 'body JSON lipsă';
  if (!str(b.sid, 64) || !/^[A-Za-z0-9-]{8,64}$/.test(b.sid)) return 'sid invalid';
  if (!str(b.name, 120) || b.name.trim().length < 2) return 'nume invalid';
  if (!str(b.bench, 32)) return 'bench invalid';
  if (!optStr(b.startedAt, 32) || !optStr(b.finishedAt, 32)) return 'dată invalidă';
  if (!Array.isArray(b.rows) || b.rows.length > 200) return 'rows invalid';
  for (const r of b.rows) {
    if (!r || !Number.isInteger(r.item) || r.item < 1 || r.item > 1000) return 'item invalid';
    if (r.ordine != null && (!Number.isInteger(r.ordine) || r.ordine < 1 || r.ordine > 1000)) return `item ${r.item}: ordine invalidă`;
    if (!['A', 'B', 'C', 'D'].includes(r.raspuns)) return `item ${r.item}: răspuns invalid`;
    if (typeof r.sigur !== 'boolean') return `item ${r.item}: sigur invalid`;
    if (!Number.isInteger(r.timp_ms) || r.timp_ms < 0 || r.timp_ms > 86400000) return `item ${r.item}: timp invalid`;
    if (!optStr(r.mentiuni, MEN_MAX)) return `item ${r.item}: mențiuni de peste ${MEN_MAX} de caractere`;
    if (!optStr(r.data_ora, 32)) return `item ${r.item}: dată invalidă`;
  }
  return null;
}

export default async function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') { res.setHeader('Allow', 'POST'); return res.status(405).json({ error: 'doar POST' }); }
  if (!sql) return res.status(503).json({ error: 'baza de date nu e conectată (lipsește DATABASE_URL)' });
  if (!accessConfigured()) return res.status(503).json({ error: 'codul de acces nu e setat (lipsește ACCESS_CODE)' });

  let b = req.body;
  if (typeof b === 'string') { try { b = JSON.parse(b); } catch { b = null; } }
  if (!codeOk(b && b.code)) return res.status(401).json({ error: 'cod de acces greșit' });
  const err = validate(b);
  if (err) return res.status(400).json({ error: err });

  try {
    await ensureSchema();
    const ua = String(req.headers['user-agent'] || '').slice(0, 300);
    const queries = [sql`
      insert into sessions (session_id, evaluator, bench, started_at, finished_at, user_agent)
      values (${b.sid}, ${b.name.trim()}, ${b.bench}, ${b.startedAt ?? null}, ${b.finishedAt ?? null}, ${ua})
      on conflict (session_id) do update
        set finished_at = coalesce(excluded.finished_at, sessions.finished_at), updated_at = now()`];
    for (const r of b.rows) {
      queries.push(sql`
        insert into answers (session_id, item, ordine, raspuns, sigur, timp_ms, mentiuni, data_ora)
        values (${b.sid}, ${r.item}, ${r.ordine ?? null}, ${r.raspuns}, ${r.sigur}, ${r.timp_ms}, ${(r.mentiuni || '').trim()}, ${r.data_ora ?? null})
        on conflict (session_id, item) do nothing`);
    }
    await sql.transaction(queries);
    return res.status(200).json({ ok: true, rows: b.rows.length });
  } catch (e) {
    console.error(e);
    return res.status(500).json({ error: 'eroare la baza de date' });
  }
}
