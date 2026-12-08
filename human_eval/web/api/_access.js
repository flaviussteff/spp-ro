// Access code shared with the raters. It lives only in the ACCESS_CODE environment variable (Vercel → Settings →
// Environment Variables), never in the repo, which is public. Compared without case and surrounding spaces.
import { timingSafeEqual } from 'node:crypto';

const norm = s => String(s).trim().toLowerCase();

export function accessConfigured() { return !!process.env.ACCESS_CODE; }

export function codeOk(code) {
  const want = process.env.ACCESS_CODE;
  if (!want || typeof code !== 'string' || code.length > 100) return false;
  const a = Buffer.from(norm(code)), b = Buffer.from(norm(want));
  return a.length === b.length && timingSafeEqual(a, b);
}
