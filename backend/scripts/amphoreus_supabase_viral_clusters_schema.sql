-- Viral-format cluster substrate for Stelle's "proven-format exemplar"
-- retrieval path. Sits on top of the existing post_embeddings table
-- (the 112k-row pgvector mirror of Jacquard linkedin_posts, populated
-- by backend/scripts/embed_linkedin_posts.py).
--
-- Pipeline:
--   1. backend/scripts/compute_viral_clusters.py pulls all rows from
--      post_embeddings, computes per-creator engagement baselines +
--      lift, runs UMAP→HDBSCAN over the 1536-d embeddings, aggregates
--      per-cluster stats, and writes back via:
--        - rpc/bulk_set_post_cluster   (cluster_id + creator_lift on each post)
--        - upsert into viral_clusters  (per-cluster summary + centroid)
--   2. Stelle's retrieve_proven_format_exemplars tool calls
--      rpc/match_proven_format_exemplars to surface 5–9 exemplars from
--      the 1–3 nearest *repeat-winning* clusters.
--
-- BL alignment: structure is discovered emergently from embeddings +
-- outcomes, NOT from hand-coded format_archetype enums (those were
-- retired 2026-04-22). See amphoreus_supabase_mirror_schema.sql for
-- the embed-mirror conventions and post_retrieval.py for the existing
-- match_posts RPC this one is modelled on.
--
-- Safe to re-run: every object uses IF NOT EXISTS / OR REPLACE.

create extension if not exists vector;


-- ---------------------------------------------------------------- post_embeddings: per-post cluster + lift
--
-- ``cluster_id``       — HDBSCAN assignment. NULL means HDBSCAN labelled
--                        the row as noise (no dense neighbourhood). Most
--                        of the corpus will be NULL; that's fine — only
--                        the dense regions matter for "proven format".
-- ``creator_lift``     — engagement_score / creator's 12-month rolling
--                        median engagement_score. NULL when the creator
--                        has fewer than 10 posts in the window (sample
--                        too small to baseline). Lift>=3 is the
--                        "creator-controlled outlier" threshold the
--                        cluster aggregator uses; downstream RPCs use
--                        lift directly to rank exemplars.
-- ``lift_computed_at`` — last time the cluster job recomputed both
--                        columns for this row. Used by the nightly
--                        stat refresh to find rows whose underlying
--                        engagement_score has been updated by the
--                        Amphoreus scrape since the last cluster pass.

alter table if exists post_embeddings
    add column if not exists cluster_id         int;
alter table if exists post_embeddings
    add column if not exists creator_lift       real;
alter table if exists post_embeddings
    add column if not exists lift_computed_at   timestamptz;

-- Partial index — only assigned posts participate in retrieval.
create index if not exists post_embeddings_cluster_idx
    on post_embeddings (cluster_id) where cluster_id is not null;


-- ---------------------------------------------------------------- viral_clusters: per-cluster summary
--
-- One row per HDBSCAN cluster. ``is_repeat_winning`` is the gate Stelle
-- filters on — the predicate is recomputed each run, so a cluster's
-- status can flip as new posts land or old ones decay out of the
-- 12-month window.
--
-- Repeat-winning predicate (current):
--     n_outliers_12mo      >= 5
--     n_distinct_creators  >= 3
--     creator_diversity    >= 0.4   -- not one creator's shtick
--     median_lift          >= 1.3
--
-- Tunable in compute_viral_clusters.py — schema doesn't enforce.
--
-- ``centroid`` is the cluster's mean post_embedding in the original
-- 1536-d space (NOT the UMAP-50d projection used for clustering).
-- Storing it raw lets the retrieval RPC compute cosine distance
-- against incoming query embeddings without a back-projection.

create table if not exists viral_clusters (
    cluster_id              int primary key,
    n_posts                 int not null,
    n_distinct_creators     int not null,
    n_outliers_12mo         int not null,
    creator_diversity       real not null,
    median_lift             real,
    p90_lift                real,
    centroid                vector(1536),
    -- Free-text human label generated post-hoc by an LLM looking at the
    -- top-N posts in the cluster. NEVER an input to filtering — surfaced
    -- to Stelle and humans for inspection only. Nullable; the cluster
    -- compute can ship without labels and a follow-up pass fills them in.
    human_label             text,
    is_repeat_winning       boolean not null default false,
    computed_at             timestamptz default now()
);

-- pgvector ANN index for nearest-cluster lookup. ``lists`` tuned for the
-- expected cluster count (low hundreds): with 112k posts and HDBSCAN
-- min_cluster_size≈50 we expect roughly 100–400 clusters total, fewer
-- still after the repeat-winning filter. ``lists=10`` keeps build cheap
-- and recall high at this scale; revisit if cluster count grows >1k.
create index if not exists viral_clusters_centroid_ivfflat
    on viral_clusters using ivfflat (centroid vector_cosine_ops)
    with (lists = 10);

create index if not exists viral_clusters_repeat_winning_idx
    on viral_clusters (is_repeat_winning) where is_repeat_winning is true;


-- ---------------------------------------------------------------- bulk_set_post_cluster RPC
--
-- The cluster compute script runs locally and needs to write
-- (cluster_id, creator_lift) for ~112k rows. Doing that as 112k
-- per-row PATCHes over PostgREST is impractical; doing it as upserts
-- means re-uploading the full row including the 1536-d embedding
-- (~690MB total) for no reason. This RPC takes a JSONB array of
-- {post_id, cluster_id, creator_lift} triples and applies them
-- server-side in one statement per call, batched at ~2000 rows by the
-- caller.

create or replace function bulk_set_post_cluster(rows jsonb)
returns int language plpgsql as $$
declare
    affected int := 0;
begin
    update post_embeddings p
    set cluster_id       = nullif(r.value->>'cluster_id', '')::int,
        creator_lift     = nullif(r.value->>'creator_lift', '')::real,
        lift_computed_at = now()
    from jsonb_array_elements(rows) as r
    where p.post_id = (r.value->>'post_id')::bigint;
    get diagnostics affected = row_count;
    return affected;
end $$;

grant execute on function bulk_set_post_cluster(jsonb) to service_role;


-- ---------------------------------------------------------------- match_proven_format_exemplars RPC
--
-- Stelle's retrieval surface for "1-for-1 references from formats that
-- have proven to work multiple times." Two-stage:
--
--   Stage A — find the 1–3 *repeat-winning* clusters whose centroid is
--             closest to the query embedding (cosine).
--   Stage B — within each, return the top k_per_cluster posts ranked by
--             ``similarity × creator_lift``. The product term up-weights
--             posts that (a) match the query semantically and (b)
--             outperformed their creator's own baseline. Posts whose
--             creator_lift is NULL (small-sample creators) fall back to
--             1.0 so they can still be retrieved on similarity alone.
--
-- Output shape mirrors match_posts where overlapping (post_id, post_text,
-- creator_username, reactions, comments, engagement_score, posted_at,
-- similarity), plus cluster-level signal (cluster_id, cluster_label,
-- cluster_median_lift) and the per-post creator_lift so Stelle can
-- explain in its planning trace why each exemplar was surfaced.

create or replace function match_proven_format_exemplars(
    query_embedding   vector(1536),
    n_clusters        int default 3,
    k_per_cluster     int default 3,
    exclude_creator   text default null,
    min_posted_after  timestamptz default null
) returns table (
    post_id              bigint,
    post_text            text,
    creator_username     text,
    reactions            int,
    comments             int,
    engagement_score     numeric,
    posted_at            timestamptz,
    cluster_id           int,
    cluster_label        text,
    cluster_median_lift  real,
    creator_lift         real,
    similarity           real
) language sql stable as $$
    with nearest_clusters as (
        select c.cluster_id,
               c.human_label,
               c.median_lift,
               1 - (c.centroid <=> query_embedding) as cluster_similarity
        from viral_clusters c
        where c.is_repeat_winning is true
          and c.centroid is not null
        order by c.centroid <=> query_embedding asc
        limit greatest(1, n_clusters)
    ),
    candidates as (
        select p.post_id,
               p.post_text,
               p.creator_username,
               p.reactions,
               p.comments,
               p.engagement_score,
               p.posted_at,
               p.cluster_id,
               nc.human_label                          as cluster_label,
               nc.median_lift                          as cluster_median_lift,
               p.creator_lift,
               (1 - (p.embedding <=> query_embedding)) as similarity,
               row_number() over (
                   partition by p.cluster_id
                   order by (
                       (1 - (p.embedding <=> query_embedding))
                       * coalesce(p.creator_lift, 1.0)
                   ) desc
               ) as rk
        from post_embeddings p
        join nearest_clusters nc on nc.cluster_id = p.cluster_id
        where (exclude_creator is null
               or p.creator_username is null
               or p.creator_username <> exclude_creator)
          and (min_posted_after is null
               or p.posted_at >= min_posted_after)
          and p.post_text is not null
    )
    select post_id, post_text, creator_username, reactions, comments,
           engagement_score, posted_at, cluster_id, cluster_label,
           cluster_median_lift, creator_lift, similarity
    from candidates
    where rk <= greatest(1, k_per_cluster)
    order by cluster_id, rk;
$$;

grant execute on function match_proven_format_exemplars(
    vector(1536), int, int, text, timestamptz
) to anon, authenticated, service_role;
