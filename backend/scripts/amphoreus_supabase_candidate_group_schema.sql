-- 2026-05-04: candidate-group support on local_posts.
--
-- Stelle now writes K ≥ 2 candidates per topic (sometimes more if she
-- thinks she can support more honest variants). The Posts tab UI groups
-- siblings into a single card with a candidate switcher so the operator
-- can compare versions with minimal scrolling.
--
-- Schema additions:
--   candidate_group_id  text  — UUID Stelle generates per topic; all
--                               candidates for that topic share this.
--                               NULL on legacy rows / non-grouped drafts
--                               (operator one-offs, Tribbie writes,
--                               manual rewrites).
--   candidate_label     text  — "A", "B", "C", "D"… within a group.
--                               Sortable for stable display order.
--
-- Idempotent. Re-running this file is a no-op.

alter table if exists local_posts
    add column if not exists candidate_group_id text,
    add column if not exists candidate_label    text;

-- Partial index: grouped rows only. Fast lookup by group_id. The frontend
-- queries list_local_posts() once per page load and groups in JS, so this
-- index mainly serves future server-side group queries (e.g., "fetch all
-- candidates for group X" if we add that endpoint).
create index if not exists local_posts_candidate_group_idx
    on local_posts (candidate_group_id)
    where candidate_group_id is not null;
