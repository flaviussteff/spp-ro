// POST /api/access  { code }  →  200 if it is the access code, 401 if not. Asked once, on the start page.
import { accessConfigured, codeOk } from './_access.js';

export default function handler(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') { res.setHeader('Allow', 'POST'); return res.status(405).json({ error: 'doar POST' }); }
  if (!accessConfigured()) return res.status(503).json({ error: 'codul de acces nu e setat (lipsește ACCESS_CODE)' });
  let b = req.body;
  if (typeof b === 'string') { try { b = JSON.parse(b); } catch { b = null; } }
  return codeOk(b && b.code) ? res.status(200).json({ ok: true }) : res.status(401).json({ error: 'cod greșit' });
}
