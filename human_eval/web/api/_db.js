// Shared database helper (files starting with _ are not exposed as endpoints by Vercel).
// DATABASE_URL is added automatically when a Neon Postgres database is connected to the project (Vercel → Storage).
import { neon } from '@neondatabase/serverless';

const url = process.env.DATABASE_URL || process.env.POSTGRES_URL;
export const sql = url ? neon(url) : null;

let ready = null;
// The tables are created on the first request, so there is no manual SQL step.
export function ensureSchema() {
  if (!ready) {
    ready = (async () => {
      await sql`create table if not exists sessions (
        session_id  text primary key,
        evaluator   text not null,
        bench       text not null,
        started_at  text,
        finished_at text,
        user_agent  text,
        created_at  timestamptz not null default now(),
        updated_at  timestamptz not null default now()
      )`;
      await sql`create table if not exists answers (
        session_id  text not null references sessions(session_id),
        item        integer not null,
        raspuns     char(1) not null,
        sigur       boolean not null,
        timp_ms     integer not null,
        mentiuni    text not null default '',
        data_ora    text,
        received_at timestamptz not null default now(),
        primary key (session_id, item)
      )`;
      // ordine = the item's position in the evaluator's random order (1..n); added after the first version
      await sql`alter table answers add column if not exists ordine integer`;
    })().catch(e => { ready = null; throw e; });
  }
  return ready;
}
