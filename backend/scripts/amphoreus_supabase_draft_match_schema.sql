-- Semantic-match attribution for Stelle drafts that got copy-pasted +
-- edited into Lineage before posting (bypassing Ordinal). The matcher
-- compares each Stelle draft's embedding against candidate LinkedIn
-- posts from the same creator within a 72h window; above-threshold
-- matches get an auto-link, borderline ones get flagged for operator
-- disambiguation.
--
-- See backend/src/services/draft_publish_matcher.py for the decision
-- rule and thresholds. Thresholds live in env so they can be re-tuned
-- from calibration runs without a code change.
--
-- Safe to re-run: every object uses IF NOT EXISTS.

-- Stelle-side embedding. Stamped at submit_draft time; backfilled by the
-- nightly matcher for any rows that missed (OpenAI blip, historical rows).
alter table if exists local_posts
    add column if not exists draft_embedding vector(1536);

-- Partial-index flag so the matcher can find embedding-less rows in
-- O(log n) without scanning the whole table.
create index if not exists local_posts_draft_embedding_null_idx
    on local_posts (id)
    where draft_embedding is null;


-- One row per resolved draft. Unmatched rows are ALSO recorded so the
-- matcher can skip them on the next run (modulo the retry policy on
-- old-unmatched rows, in case a post shows up late).
create table if not exists draft_publish_matches (
    draft_id       text primary key references local_posts(id) on delete cascade,
    provider_urn   text,                    -- matched LinkedIn URN, or null if unmatched
    similarity     numeric,                 -- top cosine similarity, 0..1
    second_best    numeric,                 -- runner-up sim; gap = similarity - second_best
    match_kind     text check (match_kind in ('auto','ambiguous','unmatched','manual')),
    candidates     jsonb,                   -- top-5 {urn, similarity, posted_at, post_text_preview}
    sim_threshold  numeric,                 -- threshold config at decision time (for audit)
    gap_threshold  numeric,                 -- gap config at decision time (for audit)
    matched_at     timestamptz default now()
);

create index if not exists draft_publish_matches_kind_idx
    on draft_publish_matches (match_kind);

create index if not exists draft_publish_matches_urn_idx
    on draft_publish_matches (provider_urn)
    where provider_urn is not null;

-- Retry cadence: unmatched rows get re-examined if their original match
-- attempt is older than a threshold (env: DRAFT_MATCH_RETRY_STALE_DAYS),
-- in case Jacquard's LinkedIn scraper picked up the post late.
create index if not exists draft_publish_matches_unmatched_retry_idx
    on draft_publish_matches (matched_at)
    where match_kind = 'unmatched';
