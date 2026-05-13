-- Parallel mirror of Jacquard's Supabase in the Amphoreus project.
--
-- Purpose: one-way Jacquard → Amphoreus snapshot + a place for
-- Amphoreus-native writes (transcript uploads, etc.) to live without
-- contaminating Jacquard. Tables are named identically to Jacquard's so
-- agent code can be switched over by changing the Supabase client only.
--
-- Conventions:
--   * PK matches Jacquard's PK so upserts are natural.
--   * No cross-table FKs — incremental sync can land parents/children
--     out of order and FK violations would wedge the job.
--   * Every table carries two bookkeeping columns:
--       _source     text DEFAULT 'jacquard'
--           Whose system owns this row. 'jacquard' = sync pulled it,
--           'amphoreus' = created locally (e.g. content-engineer
--           transcript upload). Sync worker MUST NOT overwrite
--           'amphoreus' rows.
--       _synced_at  timestamptz DEFAULT now()
--           Last time the sync worker touched this row. Used for
--           monitoring lag, not for concurrency control.
--
--   * Types are translated from database.types.ts (Jacquard repo):
--       string              → text
--       number              → numeric  (or int for obvious counters)
--       boolean             → boolean
--       Json                → jsonb
--       string[]            → text[]
--       number[]            → numeric[]
--       enum type refs      → text     (not worth mirroring the enum)
--       search_vector tsvec → tsvector
--
-- Apply via direct Postgres (Supabase SQL Editor will time out on
-- large additions; this file is fine for the initial run but re-runs
-- should use psql / psycopg directly).

-- ---------------------------------------------------------------- core

create table if not exists user_companies (
    id                         uuid primary key,
    name                       text,
    description                text,
    vertical                   text,
    website                    text,
    linkedin_url               text,
    type                       text,
    seats                      int,
    created_at                 timestamptz,
    updated_at                 timestamptz,
    trial_started_at           timestamptz,
    billing_status             text,
    cycle_start                timestamptz,
    measure_customer_id        text,
    measure_subscription_id    text,
    pre_onboarding_doc_url     text,
    domains                    text[],
    first_post_date            timestamptz,
    logo_url                   text,
    is_active                  boolean,
    assigned_am                uuid,
    posting_timezone           text,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists user_companies_name_idx on user_companies (lower(name));
create index if not exists user_companies_assigned_am_idx on user_companies (assigned_am);

create table if not exists users (
    id                              uuid primary key,
    company_id                      uuid,
    first_name                      text,
    last_name                       text,
    email                           text,
    linkedin_email                  text,
    linkedin_password_encrypted     text,
    linkedin_url                    text,
    profile_picture_url             text,
    is_internal                     boolean,
    posts_content                   boolean,
    posts_per_month                 int,
    should_scrape                   boolean,
    strategy_content                text,
    strategy_updated_at             timestamptz,
    transcript_access_mode          text,
    first_post_date                 timestamptz,
    created_at                      timestamptz,
    updated_at                      timestamptz,
    _source                         text default 'jacquard',
    _synced_at                      timestamptz default now()
);
create index if not exists users_company_id_idx on users (company_id);
create index if not exists users_linkedin_url_idx on users (linkedin_url);

-- ---------------------------------------------------------------- meetings

create table if not exists meetings (
    provider_transcript_id     text primary key,
    external_meeting_id        text,
    logical_meeting_id         text,
    meeting_key                text,
    meeting_url                text,
    meeting_platform           text,
    provider_bot_id            text,
    provider_recording_id      text,
    session_id                 text,
    server_name                text,
    source                     text,
    status                     text,
    title_source               text,
    name                       text,
    start_time                 timestamptz,
    end_time                   timestamptz,
    duration_seconds           int,
    recorded_by                uuid,
    calendar_event_id          text,
    calendar_attendees         jsonb,
    highlight_windows          jsonb,
    transcript_text            text,
    gcs_transcript_url         text,
    gcs_log_url                text,
    created_at                 timestamptz,
    updated_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists meetings_start_time_idx on meetings (start_time desc);
create index if not exists meetings_logical_idx on meetings (logical_meeting_id);

create table if not exists meeting_participants (
    provider_transcript_id     text,
    name                       text,
    email                      text,
    invite_response            text,
    was_diarized               boolean,
    -- Flags whether the participant is a Virio/FOC internal team member
    -- (true) vs. a client or external attendee (false/null). Used by
    -- ``jacquard_direct._exclude_client_meetings`` to hide client-only
    -- meetings from internal users. Missing this column once broke
    -- Stelle runs scoped to internal users — keep it synced.
    is_internal                boolean,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now(),
    primary key (provider_transcript_id, name)
);
create index if not exists meeting_participants_email_idx on meeting_participants (email);

-- ---------------------------------------------------------------- posts (Jacquard's content pipeline)

-- Jacquard's ``posts`` table — the content-plan rows that pre-date and
-- feed the LinkedIn post lifecycle. Distinct from ``linkedin_posts``
-- (actual LinkedIn engagement mirror) and ``local_posts`` (Stelle
-- drafts). Read by the CS dashboard to show client content plans.
create table if not exists posts (
    id                        bigint primary key,
    conversation_id           text,
    post_date                 timestamptz,
    status                    text,
    type                      text,
    post_text                 text,
    hook                      text,
    source_type               text,
    source_target             text,
    pofu                      text,
    pofu_target               text,
    angle                     text,
    ordinal_post_id           text,
    ordinal_labels            jsonb,
    is_approved               boolean,
    face_of_content_user_id   uuid,
    created_at                timestamptz,
    last_updated_at           timestamptz,
    _source                   text default 'jacquard',
    _synced_at                timestamptz default now()
);
create index if not exists posts_foc_user_idx on posts (face_of_content_user_id);
create index if not exists posts_created_at_idx on posts (created_at desc);

-- ---------------------------------------------------------------- linkedin

create table if not exists linkedin_posts (
    provider_urn               text primary key,
    id                         bigint,
    post_url                   text,
    post_type                  text,
    post_text                  text,
    post_text_length           int,
    hook                       text,
    hook_type                  text,
    format_archetype           text,
    tone                       text,
    target_persona             text,
    topic_tags                 text[],
    key_entities               text[],
    creator_first_name         text,
    creator_last_name          text,
    creator_headline           text,
    creator_username           text,
    creator_profile_url        text,
    has_image                  boolean,
    has_video                  boolean,
    total_images               int,
    attachments                jsonb,
    total_reactions            int,
    like_reactions             int,
    love_reactions             int,
    celebrate_reactions        int,
    insight_reactions          int,
    support_reactions          int,
    funny_reactions            numeric,
    total_comments             int,
    total_reposts              int,
    engagement_score           numeric,
    quality_score              numeric,
    is_outlier                 boolean,
    is_company_post            boolean,
    is_tofu                    boolean,
    is_mofu                    boolean,
    is_bofu                    boolean,
    is_lead_magnet             boolean,
    abm_category               text,
    abm_intent                 text,
    reshared_post_urn          text,
    posted_at                  timestamptz,
    post_last_refreshed_at     timestamptz,
    reactions_last_refreshed_at timestamptz,
    comments_last_refreshed_at timestamptz,
    synced_to_letta            boolean,
    search_vector              tsvector,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists linkedin_posts_creator_username_idx on linkedin_posts (creator_username);
create index if not exists linkedin_posts_posted_at_idx on linkedin_posts (posted_at desc);
create index if not exists linkedin_posts_engagement_idx on linkedin_posts (engagement_score desc);
create index if not exists linkedin_posts_is_outlier_idx on linkedin_posts (is_outlier) where is_outlier is true;
create index if not exists linkedin_posts_topic_tags_idx on linkedin_posts using gin (topic_tags);

create table if not exists linkedin_profiles (
    provider_urn               text primary key,
    username                   text,
    first_name                 text,
    last_name                  text,
    headline                   text,
    about                      text,
    profile_url                text,
    gcs_profile_picture_url    text,
    gcs_banner_picture_url     text,
    gender                     text,
    follower_count             int,
    connection_count           int,
    total_posts                int,
    engagement_scores          numeric[],
    location_city              text,
    location_country           text,
    location_full              text,
    canonical_city             text,
    metro_area                 text,
    has_education              boolean,
    has_work_experience        boolean,
    positions_text             text,
    skills                     jsonb,
    languages                  jsonb,
    projects                   jsonb,
    certifications             jsonb,
    search_vector              tsvector,
    last_updated_at            timestamptz,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists linkedin_profiles_username_idx on linkedin_profiles (username);

-- ---------------------------------------------------------------- research / context

create table if not exists reports (
    id                         uuid primary key,
    company_id                 uuid,
    user_id                    uuid,
    run_id                     uuid,
    report_type                text,
    title                      text,
    summary                    jsonb,
    result_json                jsonb,
    status                     text,
    error_message              text,
    csv_gcs_url                text,
    pdf_gcs_url                text,
    period_start               timestamptz,
    period_end                 timestamptz,
    completed_at               timestamptz,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists reports_company_id_idx on reports (company_id);
create index if not exists reports_user_id_idx on reports (user_id);
create index if not exists reports_type_status_idx on reports (report_type, status);

create table if not exists tone_references (
    id                         uuid primary key,
    user_id                    uuid,
    org_id                     uuid,
    source_type                text,
    url                        text,
    raw_text                   text,
    note                       text,
    preferred                  boolean,
    calibration_pair           int,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists tone_references_user_id_idx on tone_references (user_id);

create table if not exists parallel_research_results (
    id                         uuid primary key,
    run_id                     uuid,
    user_id                    uuid,
    company_id                 uuid,
    processor                  text,
    research_type              text,
    input_prompt               text,
    basis                      jsonb,
    output                     jsonb,
    duration_seconds           int,
    error                      text,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists parallel_research_company_idx on parallel_research_results (company_id);
create index if not exists parallel_research_user_idx on parallel_research_results (user_id);

-- ---------------------------------------------------------------- drafts (edit-history only; we never WRITE to these mirror rows)

create table if not exists drafts (
    id                         uuid primary key,
    user_id                    uuid,
    meeting_id                 text,
    proposal_id                uuid,
    title                      text,
    content                    text,
    publish_content            text,
    publish_content_hash       text,
    scheduled_at               timestamptz,
    scheduled_date             date,
    status                     text,
    visibility                 text,
    approved_by                text[],
    approver_ids               text[],
    link_preview               jsonb,
    linkedin_connection_id     uuid,
    linkedin_post_urn          text,
    media_attachments          jsonb,
    media_type                 text,
    post_id                    bigint,
    yjs_state                  text,
    created_at                 timestamptz,
    updated_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists drafts_user_id_idx on drafts (user_id);
create index if not exists drafts_status_idx on drafts (status);

create table if not exists draft_comments (
    id                         uuid primary key,
    draft_id                   uuid,
    user_id                    uuid,
    parent_comment_id          uuid,
    content                    text,
    selected_text              text,
    selection_start            int,
    selection_end              int,
    resolved                   boolean,
    resolved_at                timestamptz,
    resolved_by                uuid,
    created_at                 timestamptz,
    updated_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists draft_comments_draft_id_idx on draft_comments (draft_id);

create table if not exists draft_snapshots (
    id                         uuid primary key,
    draft_id                   uuid,
    created_by                 uuid,
    editor_ids                 text[],
    content_hash               text,
    content_preview            text,
    edit_count                 int,
    word_count_delta           int,
    yjs_state                  text,
    session_start              timestamptz,
    session_end                timestamptz,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists draft_snapshots_draft_id_idx on draft_snapshots (draft_id);

-- ---------------------------------------------------------------- ops / context

create table if not exists trigger_log (
    id                         uuid primary key,
    company_id                 uuid,
    source                     text,
    role                       text,
    content                    text,
    actor                      text,
    metadata                   jsonb,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists trigger_log_company_id_idx on trigger_log (company_id, created_at desc);

create table if not exists company_events (
    id                         uuid primary key,
    company_id                 uuid,
    event_type                 text,
    entity_type                text,
    entity_id                  text,
    actor_id                   uuid,
    payload                    jsonb,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists company_events_company_idx on company_events (company_id, created_at desc);

create table if not exists tasks (
    id                         uuid primary key,
    company_id                 uuid,
    type                       text,
    title                      text,
    detail                     text,
    status                     text,
    priority                   text,
    entity_type                text,
    entity_id                  text,
    payload                    jsonb,
    completed_at               timestamptz,
    dismissed_reason           text,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists tasks_company_status_idx on tasks (company_id, status);

create table if not exists slack_channels (
    provider_id                text primary key,
    provider_org_id            text,
    company_id                 uuid,
    foc_user_id                uuid,
    name                       text,
    type                       text,
    is_private                 boolean,
    is_mpim                    boolean,
    created_at                 timestamptz,
    _source                    text default 'jacquard',
    _synced_at                 timestamptz default now()
);
create index if not exists slack_channels_company_idx on slack_channels (company_id);

-- ---------------------------------------------------------------- amphoreus-native writes (NOT mirrored — authored here)
-- These tables are NOT part of the one-way Jacquard → Amphoreus sync.
-- They're Amphoreus's own authoritative stores for artifacts the
-- upstream system doesn't know about: Cyrene's strategic briefs
-- (read by Tribbie to bootstrap interviews), content-engineer
-- transcript uploads, etc. The sync worker leaves these alone.

create table if not exists cyrene_briefs (
    id                   uuid primary key default gen_random_uuid(),
    company              text not null,        -- canonical user_companies.id (UUID-stringified)
    brief                jsonb not null,       -- full strategic brief payload
    created_at           timestamptz default now(),
    created_by           text,                 -- email of the operator who ran Cyrene, or 'cron'
    run_id               text                  -- optional Amphoreus run id for traceability
);
create index if not exists cyrene_briefs_company_created_idx
    on cyrene_briefs (company, created_at desc);

-- Tribbie-captured live interview transcripts. Written by
-- tribbie._finalize_transcript after each session so Cyrene and other
-- operators on other machines can read transcripts without SSH'ing
-- into the fly machine that happened to host the capture. The local
-- fly-disk copy at memory/{company}/transcripts/*.txt is the durable
-- source of truth — this table is a mirror, not a replacement.
create table if not exists tribbie_transcripts (
    id                   uuid primary key default gen_random_uuid(),
    company              text not null,        -- slug (Tribbie callers pass the client slug today, not the user_companies uuid)
    file_name            text not null,        -- original local filename (e.g. live_interview_20260421_143012.txt)
    text                 text not null,        -- full transcript body, newline-separated diarized lines
    started_at           timestamptz not null, -- session start (client wall clock, UTC)
    duration_seconds     int,
    segment_count        int,
    source               text,                 -- 'deepgram' | 'whisper' | null
    created_at           timestamptz default now()
);
create index if not exists tribbie_transcripts_company_started_idx
    on tribbie_transcripts (company, started_at desc);
create index if not exists tribbie_transcripts_file_name_idx
    on tribbie_transcripts (file_name);

-- ---------------------------------------------------------------- cyrene manager (phase 1)
-- Cyrene's unified inbox + action-item surface. These tables power the
-- always-on cyrene_runtime process that watches Gmail/Slack and proposes
-- action items to the operator. Not mirrored from Jacquard; the sync
-- worker leaves them alone.

-- Unified event inbox: every message Cyrene should reason over gets
-- one row, regardless of source. `processed_at IS NULL` is the
-- work queue the runtime drains on each wake.
create table if not exists cyrene_events (
    id                   uuid primary key default gen_random_uuid(),
    source               text not null,            -- 'gmail' | 'slack' | 'calendar' (future)
    source_event_id      text not null,            -- external id for dedup (gmail message id, slack ts)
    company              text,                     -- client slug if routed, null if unrouted
    user_id              uuid,                     -- users.id (FOC user) if routed, null otherwise
    sender               text,                     -- email address or slack user id
    sender_display       text,                     -- pretty name for UI
    subject              text,
    body                 text,                     -- full body (can be large)
    links                text[],                   -- pre-extracted URLs
    occurred_at          timestamptz not null,     -- when the event happened upstream
    inserted_at          timestamptz default now(),
    processed_at         timestamptz,              -- null = waiting for Cyrene; set when runtime completes it
    cyrene_decision      jsonb,                    -- {"action_items":[...], "articles":[...], "skipped":"reason"}
    raw                  jsonb,                    -- full upstream payload, for later debugging / replay
    unique (source, source_event_id)
);
-- Partial index on the unprocessed queue — the runtime's hot query.
create index if not exists cyrene_events_unprocessed_idx
    on cyrene_events (occurred_at) where processed_at is null;
create index if not exists cyrene_events_user_idx
    on cyrene_events (user_id, occurred_at desc);
create index if not exists cyrene_events_company_idx
    on cyrene_events (company, occurred_at desc);

-- Proposed action items. One per Cyrene-extracted task. Shown to the
-- operator as a Slack DM with ✅/❌ buttons; status transitions on
-- button click via the /api/cyrene/slack/interactive webhook.
create table if not exists cyrene_action_items (
    id                   uuid primary key default gen_random_uuid(),
    company              text not null,
    user_id              uuid,
    title                text not null,
    reasoning            text,                     -- Cyrene's why
    urgency              text,                     -- 'low' | 'medium' | 'high'
    proposed_owner       text,                     -- 'zeng' | 'cyrene' (phase 1: always 'zeng' for outbound)
    suggested_action     text,                     -- 'update_draft' | 'message_client' | 'research' | 'schedule_interview' | 'none'
    related_draft_id     uuid,                     -- local_posts.id if the item references an existing draft
    source_event_ids     uuid[],                   -- the events that led Cyrene to propose this
    status               text default 'proposed',  -- 'proposed' | 'approved' | 'rejected' | 'done'
    slack_channel        text,                     -- set after Slack post
    slack_message_ts     text,                     -- Slack's unique ts, used for button-click lookup
    created_at           timestamptz default now(),
    resolved_at          timestamptz,
    resolution_note      text
);
create index if not exists cyrene_action_items_status_idx
    on cyrene_action_items (status, created_at desc);
create index if not exists cyrene_action_items_user_idx
    on cyrene_action_items (user_id, created_at desc);
create index if not exists cyrene_action_items_slack_ts_idx
    on cyrene_action_items (slack_message_ts) where slack_message_ts is not null;

-- Articles/links clients send over Gmail/Slack. Cyrene fetches + stores
-- the cleaned text so Stelle / future Cyrene runs can query them.
create table if not exists cyrene_articles (
    id                   uuid primary key default gen_random_uuid(),
    company              text not null,
    user_id              uuid,
    url                  text not null,
    title                text,
    text                 text,                     -- Readability-cleaned body
    sent_by              text,                     -- email or slack user id of whoever shared it
    source_event_id      uuid,                     -- which cyrene_events row referenced this url
    fetched_at           timestamptz default now(),
    fetch_status         text,                     -- 'ok' | 'failed' | 'pending'
    unique (company, url)
);
create index if not exists cyrene_articles_company_idx
    on cyrene_articles (company, fetched_at desc);

-- Runtime key/value state: throttles (last_pipeline_nudge), cursors
-- (last_gmail_poll_history_id), etc. Per (company, user_id, key).
-- user_id is NOT NULL to avoid NULL-in-PK gymnastics; for company-level
-- state, use a sentinel user_id or add a sibling table later.
create table if not exists cyrene_runtime_state (
    company              text not null,
    user_id              uuid not null,
    key                  text not null,
    value                jsonb,
    updated_at           timestamptz default now(),
    primary key (company, user_id, key)
);

-- ---------------------------------------------------------------- sync observability

-- Every sync run logs one row here. Queried by GET /api/mirror/sync-runs.
create table if not exists sync_runs (
    id                         uuid primary key default gen_random_uuid(),
    started_at                 timestamptz default now(),
    completed_at               timestamptz,
    status                     text,                 -- 'running' | 'completed' | 'failed' | 'cancelled'
    kind                       text,                 -- 'scheduled' | 'on_demand'
    scope                      text,                 -- 'global' | company_uuid
    rows_per_table             jsonb,                -- {"linkedin_posts": 123, "users": 4, ...}
    gcs_objects_copied         int,
    error                      text,
    triggered_by               text                  -- email or 'cron'
);
create index if not exists sync_runs_started_at_idx on sync_runs (started_at desc);
create index if not exists sync_runs_status_idx on sync_runs (status);
