-- Content-engineer feedback + revision history for Stelle drafts.
--
-- Two tables, tightly scoped to draft_id (text FK into local_posts.id):
--
--   * draft_feedback       — operator comments on a draft. Post-wide
--                            comments have null selection_*; inline
--                            selection-anchored comments carry start/
--                            end char offsets + quoted text, matching
--                            Jacquard's existing ``draft_comments``
--                            column shape so cross-surface joins stay
--                            trivial later.
--   * local_post_revisions — every mutation of ``local_posts.content``
--                            appends a row. Lets us revert to Stelle's
--                            original, and lays foundation for a diff
--                            UI (v2). Replaces long-term reliance on
--                            the standalone ``pre_revision_content``
--                            column.
--
-- See docs in db/local.py::update_local_post for the hook point that
-- writes revisions. See agents/cyrene.py for how rewrite_single_post
-- injects unresolved feedback into the prompt.
--
-- Safe to re-run: every object uses IF NOT EXISTS.

create table if not exists draft_feedback (
    id              uuid primary key default gen_random_uuid(),
    draft_id        text not null references local_posts(id) on delete cascade,
    -- Discriminator. The enum is intentionally loose (free text with a
    -- check) — we don't yet know what categories emerge from real use,
    -- so leave room for unplanned sources without an ALTER.
    source          text not null check (source in (
        'operator_postwide',
        'operator_inline',
        'ordinal',           -- reserved; no ingestor yet (Ordinal is being retired)
        'slack',
        'client_email'
    )),
    author_email    text,
    author_name     text,
    body            text not null,
    -- Inline selection anchor (null for post-wide comments). Column
    -- names match Jacquard's draft_comments so we can UNION later.
    selection_start integer,
    selection_end   integer,
    selected_text   text,
    -- Upstream id for externally-sourced comments (e.g. Ordinal
    -- standard-comment id, inline-comment id). Null for operator
    -- comments created in Amphoreus. Paired with the unique index
    -- below so the Ordinal ingestor can upsert idempotently — polling
    -- every hour never creates duplicate rows for the same upstream
    -- comment. Once Ordinal is retired, rows with non-null
    -- ``external_id`` are the historical record; no new writes land.
    external_id     text,
    -- Soft-resolve so content engineers can mark a comment handled
    -- without deleting the audit trail.
    resolved        boolean not null default false,
    resolved_at     timestamptz,
    resolved_by     text,
    created_at      timestamptz not null default now()
);

create index if not exists draft_feedback_draft_idx
    on draft_feedback (draft_id, created_at desc);

create index if not exists draft_feedback_unresolved_idx
    on draft_feedback (draft_id)
    where resolved = false;

-- Idempotency key for the Ordinal comment ingestor (and any future
-- external source). Partial so operator rows (external_id=null) are
-- unconstrained — two operators can leave identical comments on the
-- same draft without this blocking the insert.
create unique index if not exists draft_feedback_external_id_uidx
    on draft_feedback (draft_id, source, external_id)
    where external_id is not null;


create table if not exists local_post_revisions (
    id            uuid primary key default gen_random_uuid(),
    draft_id      text not null references local_posts(id) on delete cascade,
    content       text not null,
    -- Provenance tag so downstream eval can slice "Stelle's first shot"
    -- from "operator rewrite" from "revert" from "fact-check rewrite".
    source        text not null check (source in (
        'stelle_initial',
        'castorice_rewrite',
        'operator_edit',
        'revert_to_original',
        'rewrite_with_feedback'
    )),
    author_email  text,
    created_at    timestamptz not null default now()
);

create index if not exists local_post_revisions_draft_idx
    on local_post_revisions (draft_id, created_at desc);
