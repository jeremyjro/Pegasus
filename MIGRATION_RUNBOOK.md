# Migration runbook — flipping remaining reads to the Amphoreus mirror

This is the operational sequence to migrate the last few callers off
`get_supabase()` (→ Jacquard) and onto the Amphoreus mirror. The agent
read paths (`jacquard_direct._sb()`) already flipped. This sweep takes
the rest.

## Prep (already done)

- Mirror sync cron runs every 8 hours via `jacquard_mirror_cron.py`.
- Amphoreus Supabase holds mirrored copies of every Jacquard table the
  agents care about.
- `backend/src/db/supabase_client.py` exposes three functions:
  - `get_amphoreus_supabase()` — **use this by default.**
  - `get_jacquard_supabase()` — use *only* when the caller genuinely
    needs fresh pre-sync data (onboarding flows, maybe auth).
  - `get_supabase()` — deprecated alias for `get_jacquard_supabase`;
    kept alive so unmigrated callers still run.
- Scripts available:
  - `backend/scripts/sync_now.py` — run from your laptop when you can't
    wait for the 8h cron (new client onboarded, etc.).
  - `backend/scripts/preflight_migration.py` — runs each caller's
    representative query against the mirror and reports pass/fail.
    **Run this before every flip.**
  - `backend/scripts/check_mirror_freshness.py` — per-table row counts,
    sync timestamps, and schema-drift detection.

## Known blockers (from `preflight_migration.py` 2026-04-20)

1. **`users.role` + `users.gets_content` are referenced in `auth.py` and
   `cs.py` but don't exist in *either* database.** Pre-existing bugs;
   not caused by the migration. Fix the phantom column SELECTs
   independently.
2. **`posts` table (1,750 rows in Jacquard) is not in the mirror.**
   `cs.client_posts` reads from it. Before flipping `cs.py` we must:
   1. Add a `posts` CREATE TABLE block to
      `backend/scripts/amphoreus_supabase_mirror_schema.sql`.
   2. Add `_TableSpec("posts", cursor_col="updated_at")` (or similar)
      to `_TABLES` in `jacquard_mirror_sync.py`.
   3. Run `scripts/sync_now.py` to populate.
3. **Stale `users` delta (+10%) in the mirror.** The mirror has 77 rows
   vs Jacquard's 70. Likely soft-deletes in Jacquard the sync hasn't
   pruned. Not a migration blocker — but worth a cleanup query before
   flipping `auth.me`.

## The flip — one file at a time, in this order

**Order matters:** start with the least-critical path so a regression
doesn't block login or a Stelle run.

### 1. `backend/src/services/draft_match_worker.py` (internal-only)

Change the `_load_creator_to_company` import from
`_jacquard_client` to `get_amphoreus_supabase`. This ran fine against
Jacquard today; the mirror has the same rows. Low-stakes first flip.

### 2. `backend/src/services/linkedin_bank.py` (Irontomb corpus search)

Replace `from backend.src.db.supabase_client import get_supabase` with
`get_amphoreus_supabase`. After deploy, kick off one Irontomb run and
confirm `search_linkedin_corpus` (keyword mode) still returns real
results for a tracked creator.

### 3. `backend/src/agents/stelle.py:1420` (FOC user LinkedIn username)

Same one-line import change. After deploy, trigger a Stelle generate
and confirm the linkedin-username resolution didn't regress.

### 4. `backend/src/lib/company_resolver.py:78`

This is the canonical slug → UUID mapping; ~every request hits it.
After the flip, slug "hume" must still resolve to
`9abcb96e-8b35-4963-bb1c-1b01c146a1c4`. Smoke-test with:
```bash
uv run --project backend python -c "
from dotenv import load_dotenv; load_dotenv()
from backend.src.lib.company_resolver import resolve_with_fallback
for s in ('hume','innovocommerce','hume-andrew','trimble-mark'):
    print(s, '→', resolve_with_fallback(s))
"
```

### 5. `backend/src/api/routers/ghostwriter.py:111`

Smoke-test the ghostwriter dashboard loads a client list correctly
after deploy.

### 6. `backend/src/api/routers/cs.py` — BLOCKED

Do **not** flip until the `posts` mirror table ships. Follow the steps
in "Known blockers" #2, then flip.

### 7. `backend/src/api/routers/auth.py` — BLOCKED

Same blocker: audit the phantom `users.role` SELECT first, then flip.
Failure mode on this one is "everyone logs out" — migrate last and
with a rollback plan queued.

## Between flips

After each deploy, re-run:

```bash
uv run --project backend python backend/scripts/preflight_migration.py
uv run --project backend python backend/scripts/check_mirror_freshness.py
```

Then hit the migrated surface once in the UI. If anything 500s, the
rollback is a single-line import revert + redeploy.

## After the sweep

Once every caller has been switched, delete `get_supabase()` from
`supabase_client.py` entirely. Its existence is the only thing
preventing future callers from silently falling back to Jacquard.

## What stays on Jacquard forever

- `backend/src/services/jacquard_mirror_sync.py` — source of the sync.
  Uses `create_client(SUPABASE_URL, SUPABASE_KEY)` directly, not
  `get_supabase()`. Nothing to change.
- `backend/scripts/embed_linkedin_posts.py` — reads Jacquard source for
  corpus embedding. Same pattern.

These are the mirror's **upstream**. Everything else is downstream and
should read from Amphoreus.
