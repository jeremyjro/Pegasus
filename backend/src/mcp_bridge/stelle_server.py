#!/usr/bin/env python3
"""MCP server exposing Stelle's custom tools for Claude CLI.

The Claude CLI already provides filesystem (Read/Write/Edit/Bash/Grep/Glob)
and web (WebSearch/WebFetch) tools natively. This server exposes only the
custom tools that don't map to built-in CLI capabilities:

  - query_observations — scored post history with engagement + reactors
  - query_top_engagers — aggregated top ICP engagers
  - search_linkedin_corpus — 200K+ LinkedIn post corpus
  - execute_python — sandboxed Python with pre-loaded observations
  - write_result — terminal tool with structural validation

Irontomb (simulate_flame_chase_journey) is deliberately NOT exposed
to Stelle during generation. Previously, requiring Stelle to iterate
against Irontomb's engagement predictions collapsed her writing toward
Irontomb's taste bias (precedent-favored, LinkedIn-average). Stelle
now writes authentically; Irontomb evaluates her final drafts
post-hoc (see _process_result in stelle.py) so its predictions can
be calibrated against real engagement without distorting the writing.

Launched as a subprocess by Claude CLI via --mcp-config.
Reads config from environment variables:
  STELLE_COMPANY — client slug
  STELLE_USE_CLI_IRONTOMB — "1" to run Irontomb through CLI too (default,
    used by post-hoc evaluator, not by Stelle directly)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Any

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.src.mcp_bridge.server import MCPServer

_COMPANY = os.environ.get("STELLE_COMPANY", "")
_USE_CLI_IRONTOMB = os.environ.get("STELLE_USE_CLI_IRONTOMB", "1") in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Stateful per-run tracking
# ---------------------------------------------------------------------------
_simulate_call_count = 0
_simulate_results: list[dict] = []

# Aglaea (check_client_comfort) calls keyed by draft hash. Used by the
# submit_draft gate (2026-05-01) to refuse persistence when no comfort
# call has fired on the EXACT content being submitted. Forces Stelle to
# run one final voice-fidelity check on whatever she's actually
# shipping, even if she ran comfort on an earlier iteration.
_comfort_results: dict[str, dict] = {}

# Proven-format exemplars Stelle has seen this session (accumulated across
# every retrieve_proven_format_exemplars call). Used by the overlap-guard
# pass at submit_draft time — flags any 6-gram the draft shares with any
# exemplar she's pulled. Soft warning, not a refusal: exemplars are
# structural references, copying phrasing is the failure mode the guard
# catches.
_exemplars_seen: list[dict] = []

# Feature-discovery call counter. Counts every successful call to a
# retrieval/analysis tool that surfaces engagement-grounded data:
# retrieve_proven_format_exemplars, retrieve_similar_posts,
# retrieve_recent_peer_bangers, query_observations, execute_python.
# Used by the get_reader_reaction gate (2026-05-04) to refuse Stelle's
# first reaction call until she has actually done feature discovery —
# observed failure mode: Stelle reads workspace files for ~25 turns,
# then jumps straight to drafting without ever calling any retrieval
# tool. Prompt-level "REQUIRED, ~50-100 turns" instruction doesn't
# bind under iteration pressure; this gate makes discovery structural.
_discovery_calls: int = 0
_FEATURE_DISCOVERY_FLOOR = 8  # min retrieval calls before drafting iteration

# Per-revision search_hook coupling (2026-05-06 v6). Every successful
# search_hook call records its query string here. Critic/submit gates
# below check that the current draft's hook (first 30 chars of first
# line) appears as a substring in at least one recorded query — i.e.
# Stelle has actually searched for hooks like the one she's about to
# critique or ship. The gate is per-draft-state, not per-session-count,
# so the v3 satisficing failure ("call N times then game it") can't
# happen — if she revises the hook, the new hook needs its own search.
# Auto-injection in _handle_get_reader_reaction also internally fires a
# search_hook call before each Irontomb invocation, so the gate clears
# automatically for first-time critique on a draft. The user-driven
# explicit calls add diversity (different queries, alternate framings).
_search_hook_queries_fired: list[str] = []

# Precedent block traceability cache (2026-05-06 v7).
# _handle_get_reader_reaction builds an auto-inject precedent block
# (CLIENT TOP HOOKS + SIMILAR BANK HOOKS) that goes into Irontomb's
# critic input. We stash it here keyed by draft_hash so submit_draft
# can attribute it to the saved local_post row's process_notes —
# operator can then grep `=== HOOK PRECEDENT ===` to see EXACTLY
# what Irontomb saw when critiquing each shipped draft.
_precedent_blocks_by_hash: dict[str, str] = {}

# Run-stable CLIENT TOP HOOKS block — built lazily once per server
# process from the resolved creator_username, and reused by both
# (a) the user_prompt prefix Stelle sees at run start (option 1) and
# (b) every submit_draft's process_notes (option 3). Hash-keyed
# precedent above only fires if Stelle ran a draft through
# get_reader_reaction whose hash exactly matches submit text;
# Heather's last run shows that's empty for every shipped draft
# because she revises after Irontomb. This run-stable block does
# not depend on Irontomb being called at all.
_client_top_hooks_block_cache: str | None = None
_client_top_hooks_block_built = False

# Counter that enforces "Stelle must call get_reader_reaction at
# least once between submits." Increments on every Irontomb
# invocation, resets to 0 on every accepted submit_draft. Catches
# the regression we saw in Heather's last run where Topics 3-5
# shipped without a single Irontomb reaction.
_irontomb_calls_since_last_submit: int = 0


def _hook_was_searched(draft_text: str) -> bool:
    """True iff at least one prior search_hook query contains a 30+
    char substring of the draft's hook (first line)."""
    first_line = (draft_text.split("\n", 1)[0] or "").strip()
    if len(first_line) < 30:
        return True  # too short to gate meaningfully
    needle = first_line[:30].lower()
    return any(needle in (q or "").lower() for q in _search_hook_queries_fired)

# Pre-load scored observations on startup
_scored_observations: list[dict] = []
_client_median_engagement: float | None = None
_client_median_impressions: int | None = None


def _init_observations():
    """Load scored observations and compute median engagement."""
    global _scored_observations, _client_median_engagement, _client_median_impressions
    if not _COMPANY:
        return
    try:
        from backend.src.db.local import ruan_mei_load
        state = ruan_mei_load(_COMPANY) or {}
        _scored_observations = [
            o for o in state.get("observations", [])
            if o.get("status") in ("scored", "finalized")
        ]

        # Compute median engagement
        rates = []
        impressions = []
        for obs in _scored_observations:
            raw = (obs.get("reward") or {}).get("raw_metrics", {})
            imp = raw.get("impressions", 0)
            react = raw.get("reactions", 0)
            if imp > 0:
                rates.append(react / imp * 1000)
                impressions.append(imp)
        rates.sort()
        impressions.sort()
        if rates:
            mid = len(rates) // 2
            _client_median_engagement = (
                rates[mid] if len(rates) % 2
                else (rates[mid - 1] + rates[mid]) / 2
            )
        if impressions:
            mid = len(impressions) // 2
            _client_median_impressions = int(
                impressions[mid] if len(impressions) % 2
                else (impressions[mid - 1] + impressions[mid]) / 2
            )
    except Exception as e:
        print(f"Warning: could not load observations: {e}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Server setup
# ---------------------------------------------------------------------------
server = MCPServer("stelle-tools")


# ---------------------------------------------------------------------------
# Tool: query_observations
# ---------------------------------------------------------------------------
def _handle_query_observations(args: dict) -> str:
    from backend.src.agents.analyst import _tool_query_observations
    return _tool_query_observations(args, _scored_observations)

# query_observations intentionally NOT registered. Observation data is
# now injected up-front via memory/post-history.md at workspace stage
# time (see _build_observation_digest in stelle.py). Same raw data,
# delivered as a readable file — no tool call required.


# ---------------------------------------------------------------------------
# Tool: query_top_engagers
# ---------------------------------------------------------------------------
def _handle_query_top_engagers(args: dict) -> str:
    if not _COMPANY:
        return json.dumps({"error": "company not set"})
    limit = min(args.get("limit", 20), 50)
    try:
        from backend.src.db.local import get_top_icp_engagers
        engagers = get_top_icp_engagers(_COMPANY, limit=limit)
        return json.dumps({"count": len(engagers), "engagers": engagers}, default=str)
    except Exception as e:
        return json.dumps({"error": str(e)[:200]})

# query_top_engagers intentionally NOT registered. Went unused in
# production (5 calls across 9 sessions). We want Stelle optimizing for
# engagement first; ICP-specific scoring is a downstream concern.


# ---------------------------------------------------------------------------
# Tool: search_linkedin_corpus
# ---------------------------------------------------------------------------
def _handle_search_corpus(args: dict) -> str:
    from backend.src.agents.analyst import _tool_search_linkedin_bank
    return _tool_search_linkedin_bank(args)

# search_linkedin_corpus intentionally NOT registered. Went unused in
# production (0 calls across 9 sessions). LinkedIn-wide corpus pulls
# Stelle's taste toward LinkedIn-average polish and away from the
# client's own voice; the reference distribution she should learn from
# is her client's past top performers, which lives in
# memory/post-history.md.


# ---------------------------------------------------------------------------
# Tool: execute_python
# ---------------------------------------------------------------------------
def _handle_execute_python(args: dict) -> str:
    from backend.src.agents.analyst import _tool_execute_python
    try:
        from backend.src.utils.post_embeddings import get_post_embeddings
        emb = get_post_embeddings(_COMPANY)
    except Exception:
        emb = None
    return _tool_execute_python(args, _scored_observations, embeddings=emb)

# execute_python intentionally NOT registered. Went nearly unused in
# production (4 calls across 9 sessions). Stelle's job is writing, not
# data analysis; observation data is delivered via
# memory/post-history.md already.


# ---------------------------------------------------------------------------
# Tool: simulate_flame_chase_journey
# ---------------------------------------------------------------------------
def _handle_simulate(args: dict) -> str:
    global _simulate_call_count
    _simulate_call_count += 1

    draft = args.get("draft_text", "")
    if not draft:
        return json.dumps({"_error": "draft_text is required"})

    try:
        if _USE_CLI_IRONTOMB:
            from backend.src.mcp_bridge.claude_cli import simulate_flame_chase_journey_cli
            result = simulate_flame_chase_journey_cli(_COMPANY, draft)
        else:
            from backend.src.agents.irontomb import simulate_flame_chase_journey
            result = simulate_flame_chase_journey(_COMPANY, draft)
    except Exception as e:
        return json.dumps({"_error": f"simulate failed: {str(e)[:200]}"})

    _dh = result.get("_draft_hash", "")
    _simulate_results.append({"draft_hash": _dh, "result": result})

    # --- Gradient signal ---
    pred_eng = result.get("engagement_prediction", 0) or 0
    pred_imp = result.get("impression_prediction", 0) or 0
    gradient: dict[str, Any] = {}

    if _client_median_engagement is not None:
        delta = pred_eng - _client_median_engagement
        gradient["client_median_engagement"] = round(_client_median_engagement, 2)
        gradient["predicted_engagement"] = round(pred_eng, 2)
        gradient["delta_vs_median"] = round(delta, 2)
        if delta < 0:
            gradient["signal"] = (
                f"BELOW median by {abs(delta):.1f}. "
                f"This draft would underperform baseline. Revise and re-simulate."
            )
        else:
            gradient["signal"] = (
                f"ABOVE median by {delta:.1f}. Predicted to outperform baseline."
            )

    if _client_median_impressions is not None:
        gradient["client_median_impressions"] = _client_median_impressions
        gradient["predicted_impressions"] = pred_imp

    # Trajectory
    prev_preds = [
        sr["result"].get("engagement_prediction", 0) or 0
        for sr in _simulate_results[:-1]
        if sr["draft_hash"] == _dh
    ]
    if prev_preds:
        gradient["revision_trajectory"] = [round(p, 2) for p in prev_preds] + [round(pred_eng, 2)]
        improvement = pred_eng - prev_preds[-1]
        gradient["last_revision_delta"] = round(improvement, 2)
        if abs(improvement) < 0.5 and len(prev_preds) >= 2:
            gradient["plateau_detected"] = True
            gradient["plateau_note"] = (
                "Engagement prediction has plateaued. Ship if above median, "
                "or try a fundamentally different hook/angle if below."
            )

    if gradient:
        result["_gradient"] = gradient

    return json.dumps(result, default=str)

# simulate_flame_chase_journey intentionally NOT registered. Irontomb
# has been unplugged from Stelle's generation loop — she writes
# authentically, and Irontomb runs post-hoc on her final drafts (see
# _process_result in stelle.py). The _handle_simulate function above
# is kept dormant in case we want to expose it again as an optional
# sanity-check tool in the future, but it is not part of Stelle's
# toolbelt right now.



# ---------------------------------------------------------------------------
# Tool: get_reader_reaction (Irontomb rough-reader adversarial loop)
# ---------------------------------------------------------------------------
def _handle_get_reader_reaction(args: dict) -> str:
    global _simulate_call_count
    _simulate_call_count += 1
    draft = args.get("draft_text", "")
    if not draft:
        return json.dumps({"_error": "draft_text is required"})

    # 2026-05-07: search_hook → get_reader_reaction hash gate stripped.
    # Was added to force "search precedent before critiquing" but the
    # friction made Stelle abandon Irontomb after a few cycles. The
    # Apr-21 era — which produced the Mark Hensley + Heather batches we
    # want to match — had Irontomb directly callable with no paired
    # search required. Restoring that.

    # The 2026-05-04 feature-discovery floor here was removed when the
    # recon subprocess was restored — recon enforces discovery before
    # drafting structurally (its own subprocess, no submit_draft tool),
    # so a floor on get_reader_reaction was both redundant and would
    # block legitimate drafting iteration after recon already ran.
    # _discovery_calls counter is still maintained on retrieval tool
    # handlers in case we want to re-introduce a soft check later.

    # 2026-04-29: per-run draft-hash cache.
    #
    # Irontomb's verdicts are stochastic — the same draft critiqued
    # twice can return contradictory line-level reactions ("Vibes."
    # called "that's the line" on iter N, "every AI post does this"
    # on iter N+1). Stelle iterating on minor closer tweaks would
    # trigger fresh critic calls on a substantially-unchanged draft
    # and get whipsawed by contradictory feedback, sometimes
    # abandoning a draft her FIRST critique had rated positively
    # (Andrew Track 3 / voice-AI / Appen weekend, run f5158db7).
    #
    # Memoize on the exact draft hash. If Stelle calls
    # get_reader_reaction with the SAME text twice in a session,
    # return the cached verdict. ~10 LOC fix; no taxonomy change;
    # any actual edit to the draft yields a fresh verdict because
    # the hash changes.
    from backend.src.agents.irontomb import _draft_hash as _hash_draft
    _dh_in = _hash_draft(draft)
    for prior in _simulate_results:
        if prior.get("draft_hash") == _dh_in:
            cached = dict(prior.get("result") or {})
            cached["_cache_hit"] = True
            # Re-emit as enriched response (trajectory built below path
            # is bypassed — cached hit means Stelle didn't actually edit
            # the draft, so the trajectory is the same as last time).
            return json.dumps(cached, default=str)

    # 2026-05-07: precedent auto-injection into Irontomb stripped. Was
    # added to ground critic verdicts in landed-hook comparison; ended
    # up biasing Stelle toward "match precedent shape" rather than
    # "write the truest version of this transcript moment." The Apr-21
    # era ran Irontomb pure (gestalt + anchors only, no precedent
    # comparison fed in) and produced the Hensley/Heather batches we
    # want to match.
    try:
        from backend.src.mcp_bridge.claude_cli import use_cli
        if _USE_CLI_IRONTOMB and use_cli():
            from backend.src.mcp_bridge.claude_cli import simulate_flame_chase_journey_cli
            result = simulate_flame_chase_journey_cli(_COMPANY, draft)
        else:
            from backend.src.agents.irontomb import simulate_flame_chase_journey
            result = simulate_flame_chase_journey(_COMPANY, draft)
    except Exception as e:
        return json.dumps({"_error": f"reader call failed: {str(e)[:200]}"})

    # Bump the Irontomb-call counter — submit_draft uses this to enforce
    # the "at least one reaction per candidate" floor. Increment AFTER
    # the CLI call succeeds so a transient failure doesn't trick Stelle
    # into thinking she satisfied the gate.
    global _irontomb_calls_since_last_submit
    _irontomb_calls_since_last_submit += 1

    # Build a trajectory snapshot: the last 5 reactions from this session,
    # each with the draft's first line and length so Stelle can distinguish
    # "recent reactions on the post I'm iterating on now" from "earlier
    # reactions on a different post." Lets her see whether her edits are
    # moving the signal, not just the latest data point.
    trajectory: list[dict] = []
    for prior in _simulate_results[-5:]:
        pr_result = prior.get("result", {}) or {}
        pr_draft = prior.get("draft", "") or ""
        # Show the gestalt + every anchor (quote + reaction) so Stelle
        # sees WHICH spans got which feedback, not just a single
        # collapsed pointer. Lets her track localized signal across
        # iterations: e.g. "the closer was anchored negative on iter 1,
        # I rewrote it, anchor disappeared on iter 2 — closer is now
        # fine, leave it; the middle just acquired a negative anchor,
        # focus there next."
        pr_anchors = pr_result.get("anchors")
        if not isinstance(pr_anchors, list):
            pr_anchors = []
        trajectory.append({
            "draft_first_line": pr_draft.split("\n")[0][:80] if pr_draft else "",
            "draft_len": len(pr_draft),
            "reaction": pr_result.get("reaction", ""),
            "anchors":  pr_anchors,
        })

    # Persist THIS call so future invocations can see it as prior history.
    _dh = result.get("_draft_hash", "")
    _simulate_results.append({"draft_hash": _dh, "draft": draft, "result": result})

    # Compose the return: current reaction + trajectory so Stelle can
    # read both in one response.
    enriched = dict(result)
    if trajectory:
        enriched["_prior_reactions"] = trajectory

    # Fire-and-forget convergence log. See services/convergence_log.py
    # for the dataset-building rationale. Never raises; the critic's
    # return value is unchanged regardless of whether this succeeds.
    try:
        from backend.src.services.convergence_log import log_irontomb_call
        log_irontomb_call(_COMPANY, draft, enriched)
    except Exception:
        pass

    return json.dumps(enriched, default=str)


server.register(
    name="get_reader_reaction",
    description=(
        "Send a draft to Irontomb, a rough-reader simulator. Returns "
        "a gestalt reader-voice reaction PLUS a list of inline anchors "
        "(at least 1; one per reader-state-change moment, or one on "
        "the line that represents the texture for uniformly-meh "
        "drafts).\n\n"
        "Response shape:\n"
        "  reaction — under-15-word GESTALT reaction (net effect after "
        "the whole draft).\n"
        "  anchors  — list of {quote, reaction}. quote = verbatim 3-15 "
        "words from the draft that triggered the shift; reaction = "
        "short reader-voice response to that span. Always at least 1.\n\n"
        "Use anchors as a localized gradient: revise spans the reader "
        "anchored negatively, leave spans they didn't anchor or "
        "anchored positively. Don't rewrite what's working."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "draft_text": {"type": "string"},
        },
        "required": ["draft_text"],
    },
    handler=_handle_get_reader_reaction,
)


# ---------------------------------------------------------------------------
# Tool: write_result (terminal, with guards)
# ---------------------------------------------------------------------------
def _handle_write_result(args: dict) -> str:
    raw_json = args.get("result_json", "")
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as e:
        return json.dumps({"_error": f"Invalid JSON: {e}"})

    # Validate output structure
    from backend.src.agents.stelle import _validate_output
    passed, val_errors, val_warnings = _validate_output(parsed)
    if not passed:
        return json.dumps({
            "_error": "Validation failed",
            "errors": val_errors,
            "warnings": val_warnings,
        })

    # Per-revision search_hook gate (2026-05-06 v6). Same gate as
    # get_reader_reaction / submit_draft. Closes the v3 escape hatch
    # where Stelle bypassed all critic gates by going straight to
    # write_result. Each post's hook must have been searched.
    posts = parsed.get("posts") or []
    for i, post in enumerate(posts):
        if not isinstance(post, dict):
            continue
        body = (post.get("hook") or post.get("body") or "").strip()
        if not body:
            continue
        if not _hook_was_searched(body):
            first_line = (body.split("\n", 1)[0] or "").strip()[:80]
            return json.dumps({"_error": (
                f"write_result REFUSED — post[{i}] hook hasn't been "
                "checked against precedent. Call search_hook with "
                "this hook in the query first. Hook: "
                f"\"{first_line}\""
            )})

    # (Irontomb gates removed — simulate_flame_chase_journey is no
    # longer part of Stelle's toolbelt during generation. Final-post
    # Irontomb evaluation happens post-hoc in _process_result.)

    # Write the result to a known location so the caller can read it
    result_path = os.path.join(_PROJECT_ROOT, ".stelle_cli_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False, default=str)

    return json.dumps({
        "accepted": True,
        "n_posts": len(parsed.get("posts", [])),
        "result_path": result_path,
        "warnings": val_warnings,
    })

server.register(
    name="write_result",
    description=(
        "Submit your final posts (ends the session). Validates output "
        "structure. Pass the full output as a JSON string in result_json."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "result_json": {
                "type": "string",
                "description": "The full output JSON as a string",
            },
        },
        "required": ["result_json"],
    },
    handler=_handle_write_result,
)


# ---------------------------------------------------------------------------
# Tool: submit_draft (per-draft persistence to local_posts → Posts tab)
# ---------------------------------------------------------------------------
# CLI-mode Stelle needs parity with native-mode Stelle's submit_draft tool.
# Without this, posts generated under AMPHOREUS_USE_CLI never land in the
# local_posts table and the Posts tab on amphoreus.app stays empty.
#
# 2026-05-01: Castorice is now wired into the CLI path (was bypassed
# previously — Stelle's why_post arg went straight through and operators
# saw Stelle-style audit text in the operator-facing why_post field
# instead of Castorice's Cyrene-brief-grounded strategic-fit verdict).
# Both native and CLI paths now run through the same
# ``apply_castorice_to_submit_args`` helper, which maps:
#   args.why_post / args.process_notes  → forwarded.process_notes
#   Castorice strategic_fit_note         → forwarded.why_post
#   Castorice fact-check report          → forwarded.fact_check_report
#   Castorice citation strings           → forwarded.citation_comments
def _handle_submit_draft(args: dict) -> str:
    if not _COMPANY:
        return "Error: STELLE_COMPANY env var not set"
    from pathlib import Path as _Path
    from backend.src.agents.stelle import (
        _dispatch_submit_draft,
        apply_castorice_to_submit_args,
    )

    args = args or {}
    content = (args.get("content") or "").strip()
    if not content:
        return "Error: content is required"

    # 2026-05-07: gates stripped. Earlier versions had three gates here:
    #   - search_hook hash gate
    #   - check_client_comfort (Aglaea) hash gate
    #   - Irontomb-call floor counter
    # All three were added to fight failure modes that turned out to be
    # symptoms of an over-instructed prompt. Mark Hensley's Apr-21
    # "second opinion" post and Heather's Apr-9 "I shut up and listen"
    # were produced WITHOUT any of these gates. Removing them returns
    # Stelle to the era that produced both. Castorice still runs at
    # submit time (fact-check is orthogonal to voice). Aglaea is also
    # still registered as an MCP tool — Stelle can call it if she
    # wants, but shipping no longer depends on it.

    # 2026-05-04: Soft overlap-guard pass against proven-format exemplars
    # Stelle has pulled this session. The guard catches the failure mode
    # where Stelle borrows phrasing (6-gram lexical match) from an
    # exemplar instead of using the exemplar as a structural reference
    # only. Logs a warning but does NOT refuse — surfacing through logs
    # is the right level of friction; refusing would create a brittle
    # dependency on the cluster substrate being healthy. If overlap
    # becomes a recurring pattern in the operator review, escalate to
    # a refusal gate later.
    try:
        if _exemplars_seen:
            from backend.src.services.exemplar_overlap_guard import (
                find_overlaps, format_overlap_report,
            )
            hits = find_overlaps(content, _exemplars_seen)
            if hits:
                report = format_overlap_report(hits)
                logger.warning(
                    "[stelle_server] %d 6-gram overlap(s) with proven-format "
                    "exemplars at submit_draft for company=%s. Draft proceeds; "
                    "operator should review.\n%s",
                    len(hits), _COMPANY, report,
                )
    except Exception as exc:
        logger.debug("[stelle_server] overlap guard skipped: %s", exc)

    # 2026-05-07: process_notes precedent append stripped along with
    # the precedent injection itself. Both blocks are gone — Stelle
    # no longer sees CLIENT TOP at run start nor SIMILAR BANK at
    # critic time, so there's nothing to attach for traceability.
    # process_notes is now just Stelle's own audit trail (original +
    # reaction trail).

    try:
        forwarded = apply_castorice_to_submit_args(_COMPANY, args)
    except Exception as e:
        # apply_castorice never raises by design, but guard anyway —
        # if Castorice itself fails fully, fall through to raw dispatch
        # so the draft still persists.
        logger.warning("[stelle_server] Castorice wrap failed: %s", e)
        forwarded = dict(args)

    # The native dispatcher pulls company from env (STELLE_COMPANY_KEYWORD /
    # DATABASE_COMPANY_ID), so we just forward args + a workspace root.
    # Root is only used for the markdown mirror path; CWD-relative is fine.
    try:
        result = _dispatch_submit_draft(_Path("."), forwarded)
    except Exception as e:
        return f"Error: submit_draft failed: {e}"
    # Reset the Irontomb-call counter so the floor applies fresh per
    # candidate (Stelle has to call get_reader_reaction again before
    # her next submit). Only reset on success — failed dispatches
    # leave the counter intact so the operator gets a fair retry.
    _irontomb_calls_since_last_submit = 0
    return result


server.register(
    name="submit_draft",
    description=(
        "Persist one final draft to the Posts tab (local_posts table, "
        "reviewable at amphoreus.app/ghostwriter/{company}). Call this once "
        "per finished candidate. Returns a confirmation + draft_id.\n\n"
        "Args:\n"
        "  user_slug (required): which FOC user this post is for\n"
        "  content (required): the final markdown post text\n"
        "  scheduled_date (optional): YYYY-MM-DD slot (tomorrow or later)\n"
        "  publication_order (optional): 1, 2, 3… for multi-topic runs.\n"
        "  process_notes (optional): Stelle's audit trail (verbatim "
        "    original draft + final Irontomb reaction + diff rationale).\n"
        "  why_post (optional): operator-facing rationale (Castorice).\n"
        "  candidate_group_id (optional): UUID shared across all "
        "    candidates for the same topic. The Posts tab groups "
        "    siblings by this field and renders one card with a "
        "    switcher. Generate one UUID per topic, reuse across every "
        "    submit_draft call for that topic.\n"
        "  candidate_label (optional): 'A', 'B', 'C', 'D', … "
        "    identifying this draft within its group. Required when "
        "    candidate_group_id is set."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "user_slug": {"type": "string"},
            "content": {"type": "string"},
            "scheduled_date": {"type": "string"},
            "publication_order": {"type": "integer"},
            "process_notes": {"type": "string"},
            "why_post": {"type": "string"},
            "candidate_group_id": {"type": "string"},
            "candidate_label": {"type": "string"},
        },
        "required": ["user_slug", "content"],
    },
    handler=_handle_submit_draft,
)


# ---------------------------------------------------------------------------
# check_client_comfort — Aglaea gate (brand-safety + voice fit)
# ---------------------------------------------------------------------------
# In API mode this tool lives as a Python tool_handlers entry in
# stelle.py:3913. In CLI mode Stelle can't reach that handler, so the
# tool was invisible — she couldn't call Aglaea at all. Register it
# here as an MCP tool so CLI-mode Stelle has the same draft-gating
# affordance. Handler just delegates to the same Python function the
# API path uses, keeping the semantics identical across modes.

def _handle_check_client_comfort(args: dict) -> str:
    import json as _json
    import os as _os
    draft = (args.get("draft_text") or args.get("draft") or "").strip()
    if not draft:
        return _json.dumps({"_error": "draft_text is required"})
    user_slug = (_os.environ.get("DATABASE_USER_SLUG") or "").strip() or None
    company = _COMPANY
    try:
        from backend.src.agents.aglaea import evaluate_client_comfort
        result = evaluate_client_comfort(
            draft,
            user_slug=user_slug,
            company_slug=company,
        )
        # Track this call for the submit_draft gate. Hash the exact
        # draft text so submit_draft can verify comfort fired on
        # *this* content (not a stale earlier iteration).
        try:
            from backend.src.agents.irontomb import _draft_hash as _hash_draft
            _comfort_results[_hash_draft(draft)] = {
                "result": result,
                "draft_first_line": draft.split("\n", 1)[0][:80],
                "draft_len": len(draft),
            }
        except Exception:
            pass
        # Fire-and-forget convergence log. See services/convergence_log.py
        # for the dataset-building rationale. Never raises; the critic's
        # return value is unchanged regardless of whether this succeeds.
        try:
            from backend.src.services.convergence_log import log_aglaea_call
            log_aglaea_call(company, draft, result)
        except Exception:
            pass
        return _json.dumps(result, default=str)
    except Exception as e:
        return _json.dumps({"_error": f"aglaea failed: {str(e)[:200]}"})


# ---------------------------------------------------------------------------
# retrieve_similar_posts — cross-creator corpus precedence search
# ---------------------------------------------------------------------------
# Registered in both CLI mode (here) and API mode (stelle.py::_TOOL_HANDLERS).
# Backed by the ~390k-post Jacquard mirror + post_embeddings pgvector index;
# lets Stelle escape the FOC's local posting basin by querying cross-creator
# patterns grounded in real engagement numbers.

def _handle_retrieve_similar_posts(args: dict) -> str:
    global _discovery_calls
    import json as _json
    try:
        from backend.src.services.post_retrieval import retrieve_similar_posts
    except Exception as exc:
        return _json.dumps({"count": 0, "posts": [], "error": f"import failed: {exc}"})
    query = (args.get("query") or "").strip()
    if not query:
        return _json.dumps({"count": 0, "posts": [], "error": "query is required"})
    k = int(args.get("k") or 10)
    k = max(1, min(k, 50))
    min_reactions = int(args.get("min_reactions") or 0)
    exclude_creator = args.get("exclude_creator") or None
    try:
        rows = retrieve_similar_posts(
            query=query, k=k, min_reactions=min_reactions,
            exclude_creator=exclude_creator,
        )
        _discovery_calls += 1
    except Exception as exc:
        return _json.dumps({"count": 0, "posts": [], "error": str(exc)[:400]})
    return _json.dumps({"count": len(rows), "posts": rows}, default=str)


server.register(
    name="retrieve_similar_posts",
    description=(
        "Semantic search over the 390k-post LinkedIn corpus (Jacquard mirror "
        "+ OpenAI text-embedding-3-small vectors). Returns real posts with "
        "engagement numbers — use it to ground new angles in proven structures "
        "from other creators, escape a single FOC's local basin, or find "
        "precedent for a risky take.\n\n"
        "Express any content-type filtering directly in the natural-language "
        "query (e.g. 'first-person narrative about failure, NOT a product "
        "announcement'). No hand-labeled archetype filter.\n\n"
        "Args:\n"
        "  query (required): natural-language description of what to search for\n"
        "  k (optional, default 10, max 50): number of posts to return\n"
        "  min_reactions (optional): only return posts at or above this count\n"
        "  exclude_creator (optional): LinkedIn username to omit (e.g. the current client)"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":              {"type": "string"},
            "k":                  {"type": "integer"},
            "min_reactions":      {"type": "integer"},
            "exclude_creator":    {"type": "string"},
        },
        "required": ["query"],
    },
    handler=_handle_retrieve_similar_posts,
)


# ---------------------------------------------------------------------------
# retrieve_proven_format_exemplars — repeat-winning structural references
# ---------------------------------------------------------------------------
# Backed by the viral_clusters table + match_proven_format_exemplars RPC
# (see backend/scripts/amphoreus_supabase_viral_clusters_schema.sql).
# Returns posts from clusters that ≥3 distinct creators have outperformed
# their own baseline within — "proven structural pattern" set, not
# "single-creator viral fluke" set. Stelle uses these as STRUCTURAL
# references (cadence, hook geometry, friction placement), NOT content
# references — see exemplar_overlap_guard.py for the 6-gram lexical
# guard that fires post-generation if she copies phrasing.

def _handle_retrieve_proven_format_exemplars(args: dict) -> str:
    global _discovery_calls
    import json as _json
    try:
        from backend.src.services.post_retrieval import (
            retrieve_proven_format_exemplars,
        )
    except Exception as exc:
        return _json.dumps(
            {"count": 0, "exemplars": [], "error": f"import failed: {exc}"}
        )
    query = (args.get("query") or "").strip()
    if not query:
        return _json.dumps(
            {"count": 0, "exemplars": [], "error": "query is required"}
        )
    n_clusters = max(1, min(int(args.get("n_clusters") or 3), 10))
    k_per_cluster = max(1, min(int(args.get("k_per_cluster") or 3), 10))
    exclude_creator = args.get("exclude_creator") or None
    lookback_days = int(args.get("lookback_days") or 540)
    try:
        rows = retrieve_proven_format_exemplars(
            query=query,
            n_clusters=n_clusters,
            k_per_cluster=k_per_cluster,
            exclude_creator=exclude_creator,
            lookback_days=lookback_days,
        )
        _discovery_calls += 1
    except Exception as exc:
        return _json.dumps(
            {"count": 0, "exemplars": [], "error": str(exc)[:400]}
        )
    # Record for the overlap-guard pass at submit_draft. Dedup by post_id.
    seen_ids = {e.get("post_id") for e in _exemplars_seen}
    for row in rows:
        if row.get("post_id") not in seen_ids:
            _exemplars_seen.append(row)
            seen_ids.add(row.get("post_id"))
    return _json.dumps({"count": len(rows), "exemplars": rows}, default=str)


server.register(
    name="retrieve_proven_format_exemplars",
    description=(
        "Retrieve 1-for-1 reference posts from STRUCTURAL clusters that "
        "≥3 distinct creators have outperformed their own baseline "
        "within — i.e., formats that have proven to work multiple "
        "times across the corpus, not single-creator viral flukes.\n\n"
        "Use these as STRUCTURAL references (cadence, hook geometry, "
        "paragraph rhythm, where the friction lives), NOT content "
        "references. Borrow rhythm and tension placement; do NOT borrow "
        "claims, anecdotes, specifics, or n-grams ≥6 words. The "
        "exemplar_overlap_guard runs at submit_draft time and will "
        "flag any sentence-level copying for rewrite.\n\n"
        "Distinct from retrieve_similar_posts: that tool returns the "
        "most semantically-similar posts regardless of how their "
        "engagement compares to their author's own baseline. This tool "
        "ONLY returns posts whose embedding cluster has been scored as "
        "'repeat-winning' (≥3 distinct creators, ≥5 outliers in the "
        "last 12 months, median post in the cluster outperformed "
        "creator baselines by ≥30%). Empty result means no "
        "repeat-winning cluster centroid is close enough to the query — "
        "fall back to retrieve_similar_posts.\n\n"
        "Args:\n"
        "  query (string, required): free-text description of the "
        "    structural pattern or topic you're looking for.\n"
        "  n_clusters (int, optional, 1-10, default 3): how many "
        "    nearest repeat-winning clusters to draw exemplars from.\n"
        "  k_per_cluster (int, optional, 1-10, default 3): exemplars "
        "    per cluster.\n"
        "  exclude_creator (string, optional): LinkedIn username to "
        "    drop (always pass the current client to avoid retrieving "
        "    their own posts).\n"
        "  lookback_days (int, optional, default 540 ≈ 18 months)."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":           {"type": "string"},
            "n_clusters":      {"type": "integer"},
            "k_per_cluster":   {"type": "integer"},
            "exclude_creator": {"type": "string"},
            "lookback_days":   {"type": "integer"},
        },
        "required": ["query"],
    },
    handler=_handle_retrieve_proven_format_exemplars,
)


# ---------------------------------------------------------------------------
# retrieve_recent_peer_bangers — temporal + engagement-ranked retrieval
# ---------------------------------------------------------------------------
# Same corpus as retrieve_similar_posts, but filtered to posts from the last
# N days and re-ranked by engagement within that window. Grounds Stelle in
# what's landing with the audience RIGHT NOW rather than all-time-great
# reference posts that may use stale hook patterns. See
# services/post_retrieval.py::retrieve_recent_peer_bangers for mechanics.

def _handle_retrieve_recent_peer_bangers(args: dict) -> str:
    global _discovery_calls
    import json as _json
    try:
        from backend.src.services.post_retrieval import retrieve_recent_peer_bangers
    except Exception as exc:
        return _json.dumps({"count": 0, "posts": [], "error": f"import failed: {exc}"})
    query = (args.get("query") or "").strip()
    if not query:
        return _json.dumps({"count": 0, "posts": [], "error": "query is required"})
    k = int(args.get("k") or 5)
    k = max(1, min(k, 20))
    lookback_days = int(args.get("lookback_days") or 14)
    lookback_days = max(1, min(lookback_days, 90))
    min_reactions = int(args.get("min_reactions") or 50)
    exclude_creator = args.get("exclude_creator") or None
    try:
        rows = retrieve_recent_peer_bangers(
            query=query,
            lookback_days=lookback_days,
            min_reactions=min_reactions,
            k=k,
            exclude_creator=exclude_creator,
        )
        _discovery_calls += 1
    except Exception as exc:
        return _json.dumps({"count": 0, "posts": [], "error": str(exc)[:400]})
    return _json.dumps(
        {"count": len(rows), "lookback_days": lookback_days, "posts": rows},
        default=str,
    )


server.register(
    name="retrieve_recent_peer_bangers",
    description=(
        "Like retrieve_similar_posts, but filtered to posts from the last "
        "N days (default 14) and re-ranked by engagement_score within that "
        "window rather than by similarity. Use this to ground a draft in "
        "what's landing with the audience RIGHT NOW — hook patterns, "
        "topical framings, structural moves that worked this week. "
        "LinkedIn's feed has no memory at multi-year timescales, so "
        "all-time bangers are often poor current reference.\n\n"
        "Express any content-type filtering directly in the query "
        "(e.g. 'first-person narrative, NOT product promo').\n\n"
        "Args:\n"
        "  query (required): natural-language description of the kind of "
        "reference post you're looking for\n"
        "  lookback_days (optional, default 14, max 90): temporal window\n"
        "  min_reactions (optional, default 50): absolute engagement floor\n"
        "  k (optional, default 5, max 20): number of results\n"
        "  exclude_creator (optional): always pass the current client here"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":              {"type": "string"},
            "lookback_days":      {"type": "integer"},
            "min_reactions":      {"type": "integer"},
            "k":                  {"type": "integer"},
            "exclude_creator":    {"type": "string"},
        },
        "required": ["query"],
    },
    handler=_handle_retrieve_recent_peer_bangers,
)


server.register(
    name="check_client_comfort",
    description=(
        "Policy / brand-safety / voice-fit gate (Aglaea). Evaluates whether "
        "the target FOC user would be comfortable publishing the draft AS-IS. "
        "Returns a structured verdict {pass|soften|rewrite, concerns[], "
        "suggested_edits?, summary}. Use this BEFORE submit_draft on any "
        "post that touches sensitive territory (first-person claims, numbers, "
        "political/legal ground, comparisons to named competitors). Cheap — "
        "single Claude call, no tool loop.\n\n"
        "Args:\n"
        "  draft_text (required): the draft content to evaluate"
    ),
    input_schema={
        "type": "object",
        "properties": {
            "draft_text": {"type": "string"},
        },
        "required": ["draft_text"],
    },
    handler=_handle_check_client_comfort,
)


# ---------------------------------------------------------------------------
# Hypothesis: posts are built from the hook up. A weak hook can't be
# rescued by a strong body; a strong hook gives even an OK body a
# chance. So Stelle is forced to study what hooks land — for THIS
# client and across the wider bank — before committing to the 3
# hooks she'll build her K=3 candidates on.
#
# Tools are pure data accessors: PostgREST queries against
# linkedin_posts. No semantic RPC dependency (match_posts currently
# times out at Supabase's statement_timeout on the 112k-row mirror —
# that's a separate issue). No "consider X" hints in docstrings;
# Stelle figures out what dimensions to explore on her own.

_LINKEDIN_POSTS_REST_BASE = "/rest/v1/linkedin_posts"
_HOOK_FIELD_SELECT = (
    "provider_urn,creator_username,hook,post_text,posted_at,"
    "total_reactions,total_comments"
)


def _hooks_query_env_amphoreus() -> tuple[str, dict] | None:
    """Amphoreus mirror creds (umohgnhagnjoxbamhjmp, ~112k posts).
    Used for THIS-CLIENT hook queries — engagement counts here are
    fresher than Jacquard for tracked creators (Apify hourly scrape
    feeds Amphoreus first)."""
    import os as _os
    url = _os.environ.get("AMPHOREUS_SUPABASE_URL", "").strip()
    key = _os.environ.get("AMPHOREUS_SUPABASE_KEY", "").strip()
    if not url or not key:
        return None
    return url, {"apikey": key, "Authorization": f"Bearer {key}"}


def _hooks_query_env_jacquard() -> tuple[str, dict] | None:
    """Jacquard / Virio bank creds (ylplirptcybuzxnecsgp, ~397k posts).
    3.5x larger than the Amphoreus mirror and the actual ground truth
    for cross-creator hook patterns — most non-roster creators
    (Spencer Knight, Joanna Sadowska, Vas Narasimhan, etc.) only
    exist here. Used for BANK and POST-ANATOMY queries."""
    import os as _os
    url = _os.environ.get("SUPABASE_URL", "").strip()
    key = _os.environ.get("SUPABASE_KEY", "").strip()
    if not url or not key:
        return None
    return url, {"apikey": key, "Authorization": f"Bearer {key}"}


# Backwards-compat shim so existing call sites keep working.
_hooks_query_env = _hooks_query_env_amphoreus


def _extract_hook_compact(post: dict) -> str:
    """First sentence/line of the post, capped at the LinkedIn pre-fold
    size. Falls back to the dedicated `hook` column when populated."""
    h = (post.get("hook") or "").strip()
    if h:
        return h[:160]
    body = (post.get("post_text") or "").strip()
    if not body:
        return ""
    first_line = next(
        (ln.strip() for ln in body.splitlines() if ln.strip()), ""
    )
    return first_line[:160]


# --- search_hook ---------------------------------------------------------
# Single hook-discovery tool. Pinecone-backed semantic search over the
# linkedin-posts index (241k vectors, namespace v2, 1536-dim cosine);
# different queries return different hooks. Replaces the two earlier
# top-by-reactions tools whose results were near-identical across calls
# (top-by-reactions has low diversity). Hook + post_text strings come
# from Jacquard via URN join (Pinecone metadata doesn't carry the full
# text). Optional creator_username filter folds in the
# top-client-hooks use case (search_hook query=client-domain-keywords
# creator_username=THIS-CLIENT) without needing a separate tool.

def _handle_search_hook(args: dict) -> str:
    import json as _json
    import os as _os
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    query = (args.get("query") or "").strip()
    if not query:
        return _json.dumps({"_error": "query is required"})
    k = int(args.get("k") or 10)
    k = max(1, min(k, 30))
    creator_username = (args.get("creator_username") or "").strip() or None
    exclude_creator = (args.get("exclude_creator") or "").strip() or None
    min_reactions_arg = args.get("min_reactions")
    min_reactions = int(min_reactions_arg) if min_reactions_arg is not None else None
    since_days_arg = args.get("since_days")
    since_days = int(since_days_arg) if since_days_arg is not None else None

    pc_key = _os.environ.get("PINECONE_API_KEY", "").strip()
    oai_key = _os.environ.get("OPENAI_API_KEY", "").strip()
    if not pc_key:
        return _json.dumps({"_error": "PINECONE_API_KEY missing"})
    if not oai_key:
        return _json.dumps({"_error": "OPENAI_API_KEY missing"})

    try:
        from pinecone import Pinecone
        from openai import OpenAI
    except Exception as exc:
        return _json.dumps({"_error": f"sdk import failed: {str(exc)[:200]}"})

    try:
        pc = Pinecone(api_key=pc_key)
        idx = pc.Index("linkedin-posts")
        oai = OpenAI(api_key=oai_key)
        emb = oai.embeddings.create(input=query, model="text-embedding-3-small")
        qvec = emb.data[0].embedding

        # Pinecone metadata filter: scope to one creator if asked,
        # and/or scope to recent posts (last N days). Over-pull k*4
        # so post-filters (min_reactions, exclude_creator, agency-start
        # cutoff for known Virio clients) have headroom.
        candidate_k = min(k * 4, 100)
        pinecone_filter: dict = {}
        if creator_username:
            pinecone_filter["creator_username"] = {"$eq": creator_username}
        if since_days:
            since_epoch = int((_dt.now(_tz.utc) - _td(days=since_days)).timestamp())
            pinecone_filter["posted_at"] = {"$gte": since_epoch}
        # When the search is scoped to a single creator AND that creator is
        # a known Virio client, set the posted_at floor to their agency-
        # start (overriding since_days). Agency-start is the EARLIEST
        # point we want to surface — narrowing past it (with the 21-day
        # default for instance) excludes the wider Virio-era voice that
        # IS what we want for known clients. For unknown clients
        # since_days remains the floor. Cross-creator searches apply
        # the per-creator filter in the post-filter loop below.
        from backend.src.services.post_bundle import agency_start_iso
        if creator_username:
            ag_iso = agency_start_iso(creator_username=creator_username)
            if ag_iso:
                from datetime import datetime as _dt2, timezone as _tz2
                ag_epoch = int(
                    _dt2.fromisoformat(ag_iso).replace(tzinfo=_tz2.utc).timestamp()
                )
                pinecone_filter["posted_at"] = {"$gte": ag_epoch}

        kwargs = dict(
            vector=qvec,
            top_k=candidate_k,
            namespace="v2",
            include_metadata=True,
        )
        if pinecone_filter:
            kwargs["filter"] = pinecone_filter
        res = idx.query(**kwargs)
        matches = res.get("matches", [])
    except Exception as exc:
        return _json.dumps({"_error": f"pinecone query failed: {str(exc)[:300]}"})

    # Filter on Pinecone metadata, then re-rank by hybrid
    # score = similarity * log10(reactions + 10). Pure cosine
    # surfaces nearly-identical hooks with low engagement (useful
    # for validation, useless for revision); pure engagement
    # surfaces viral hooks with no relevance. The hybrid score
    # tilts toward proven-performing hooks within the relevance
    # ballpark — what Stelle wants when she's looking for stronger
    # alternatives to her own draft hooks.
    import math
    from backend.src.services.post_bundle import agency_start_iso as _agency_start_iso
    kept_all = []
    for m in matches:
        md = m.get("metadata") or {}
        cu = (md.get("creator_username") or "").strip()
        rx = md.get("total_reactions") or 0
        if exclude_creator and cu == exclude_creator:
            continue
        if min_reactions is not None and rx < min_reactions:
            continue
        # Per-creator agency-start cutoff for cross-corpus searches. When
        # the match's creator is a known Virio client, drop the row if the
        # post predates their agency-start. (For single-creator searches
        # this was already enforced at the Pinecone layer above; harmless
        # to re-check here.)
        ag_iso = _agency_start_iso(creator_username=cu) if cu else None
        if ag_iso:
            posted_epoch = md.get("posted_at") or 0
            from datetime import datetime as _dt3, timezone as _tz3
            ag_epoch = int(
                _dt3.fromisoformat(ag_iso).replace(tzinfo=_tz3.utc).timestamp()
            )
            if posted_epoch and posted_epoch < ag_epoch:
                continue
        sim = float(m.get("score") or 0.0)
        hybrid = sim * math.log10(rx + 10)
        kept_all.append((hybrid, m, md))
    if not kept_all:
        return _json.dumps({"count": 0, "hooks": []})
    # Re-rank by hybrid desc, take top k.
    kept_all.sort(key=lambda t: t[0], reverse=True)
    kept = [(m, md) for _, m, md in kept_all[:k]]

    # Batch-fetch hook + post_text from Jacquard by URN list.
    urns = [m["id"] for m, _ in kept]
    hooks_by_urn: dict[str, dict] = {}
    env = _hooks_query_env_jacquard()
    if env is not None:
        url, headers = env
        try:
            import httpx as _httpx
            urn_filter = ",".join(f'"{u}"' for u in urns)
            r = _httpx.get(
                f"{url}{_LINKEDIN_POSTS_REST_BASE}",
                params={
                    "select":       "provider_urn,hook,post_text",
                    "provider_urn": f"in.({urn_filter})",
                    "limit":        str(len(urns)),
                },
                headers=headers,
                timeout=15.0,
            )
            r.raise_for_status()
            for row in r.json() or []:
                hooks_by_urn[row.get("provider_urn")] = row
        except Exception:
            pass

    out = []
    for m, md in kept:
        urn = m["id"]
        text_row = hooks_by_urn.get(urn) or {}
        h = (text_row.get("hook") or "").strip() or _extract_hook_compact({
            "hook": "",
            "post_text": text_row.get("post_text") or "",
        })
        out.append({
            "provider_urn":     urn,
            "creator_username": md.get("creator_username"),
            "similarity":       round(float(m.get("score") or 0.0), 3),
            "hook":             h,
            "total_reactions":  md.get("total_reactions") or 0,
            "total_comments":   md.get("total_comments") or 0,
            "format_archetype": md.get("format_archetype"),
            "hook_type":        md.get("hook_type"),
            "topic_tags":       md.get("topic_tags"),
            "target_persona":   md.get("target_persona"),
            "tone":             md.get("tone"),
            "is_outlier":       md.get("is_outlier"),
        })
    # Track this query for the per-revision hash gate on
    # get_reader_reaction / submit_draft / write_result.
    _search_hook_queries_fired.append(query)
    return _json.dumps({"count": len(out), "hooks": out}, default=str)


def _resolve_client_creator_username() -> str | None:
    """Resolve the current FOC's LinkedIn handle from env. Used by
    the auto-inject precedent builder to scope the CLIENT TOP HOOKS
    block. Falls back to the legacy memory/<company>/linkedin_username.txt
    file when env-based resolution doesn't fire."""
    try:
        from backend.src.agents.stelle import _resolve_linkedin_username
        import os as _os
        user_id = (_os.environ.get("DATABASE_USER_UUID") or "").strip() or None
        return _resolve_linkedin_username(_COMPANY, user_id=user_id)
    except Exception:
        return None


def get_client_top_hooks_block(creator_username: str | None = None) -> str:
    """Return the run-stable CLIENT TOP HOOKS block (top-5 non-
    promotional hooks from this client's recent published posts,
    engagement-ranked, agency-start-filtered).

    Built lazily on first call and cached for the rest of the server
    process lifetime. Used by:

      - claude_cli.run_stelle_cli (option 1) to prepend a "RECENT
        TOP HOOKS FROM YOUR CLIENT" section to Stelle's user_prompt
        so she sees voice/length anchors at run start, regardless of
        whether she ever calls get_reader_reaction.
      - _handle_submit_draft (option 3) to append the same block to
        every persisted draft's process_notes, so the operator can
        always inspect WHAT precedent informed the run — even when
        Stelle skipped Irontomb (the previous hash-keyed precedent
        cache only fired when the submitted text exactly matched
        what Irontomb saw, which Heather's last run hit zero times).

    ``creator_username`` is an explicit override for callers that
    can't rely on env-based resolution. The parent process (run_stelle_cli)
    knows the client's username from its own resolver and passes it
    in directly — STELLE_COMPANY env is only set inside the MCP
    subprocess, so the env-based path returns nothing in the parent.

    Returns "" when the creator can't be resolved or the fetch fails;
    callers should degrade gracefully by treating "" as "no block".
    """
    global _client_top_hooks_block_cache, _client_top_hooks_block_built
    if _client_top_hooks_block_built and not creator_username:
        return _client_top_hooks_block_cache or ""
    creator = (creator_username or "").strip() or _resolve_client_creator_username()
    if not creator:
        # Don't memoize a negative result when no override was passed
        # — env may become resolvable later if this process forks.
        if creator_username:
            _client_top_hooks_block_built = True
            _client_top_hooks_block_cache = ""
        return ""
    try:
        rows = _fetch_client_top_hooks(creator, top_n=5, since_days=21) or []
    except Exception:
        _client_top_hooks_block_cache = ""
        return ""
    if not rows:
        _client_top_hooks_block_cache = ""
        return ""
    lines = [
        f"=== RECENT TOP HOOKS FROM @{creator} (your voice + length anchor) ===",
        "Engagement-ranked, non-promotional, agency-start-filtered. These are",
        "what's actually landing for this audience right now. Match this register;",
        "don't sprawl past these in length without earning it.",
        "",
    ]
    for r in rows:
        rx = r.get("total_reactions") or 0
        cm = r.get("total_comments") or 0
        h = (r.get("hook") or "").strip()
        if not h:
            h = (r.get("post_text") or "").split("\n", 1)[0][:160]
        h = h.replace("\n", " ").strip()
        body_chars = len((r.get("post_text") or "").strip())
        lines.append(f"- [{rx} reactions, {cm} comments, {body_chars} chars] {h}")
    lines.append("=== END RECENT TOP HOOKS ===")
    block = "\n".join(lines)
    _client_top_hooks_block_cache = block
    _client_top_hooks_block_built = True
    return block


import re as _re

# Heuristic promotional-hook filter. Surfacing brand-promo / event-promo
# / "excited to announce" hooks as "what works for this audience"
# anchors Stelle to the wrong shape, even when those hooks legitimately
# top engagement (Trimble's "Las Vegas skyline" 1218rx is a real number
# but reflects company scale + viral moment, not craft worth imitating).
# Filter is conservative: when uncertain, drop. Better to surface fewer
# but craft-anchored examples than to confirm corporate-promo as the
# successful shape.
_PROMOTIONAL_HOOK_PATTERNS = [
    # Company-name-as-PR-subject (e.g. "Trimble Inc. is taking over...")
    _re.compile(r"^[A-Z][\w&,'.\-]+(\s+[A-Z][\w&,'.\-]+)*\s+(Inc\.?|LLC|Ltd\.?|Corp\.?|Corporation|Co\.?)\b", _re.IGNORECASE),
    # "Excited/Thrilled/Honored to announce/share/launch..." family
    _re.compile(r"\b(excited|thrilled|honored|proud|delighted|pleased|stoked|grateful|humbled)\s+to\s+(announce|share|launch|introduce|present|partner|welcome|reveal|unveil|join|host)\b", _re.IGNORECASE),
    # First-person variants ("I'm thrilled to..." / "We are proud to...")
    _re.compile(r"^\s*(I'?m|I\s+am|We'?re|We\s+are)\s+(thrilled|excited|honored|proud|delighted|pleased|humbled|stoked)\b", _re.IGNORECASE),
    # Event / booth signage
    _re.compile(r"\b(join us|come find us|stop by|come see us|visit us|find us)\b.{0,30}\b(at|booth|conference|event|stand|show)\b", _re.IGNORECASE),
    _re.compile(r"\bbooth\s*#?\s*\d+\b", _re.IGNORECASE),
    # Brand-takeover / product-launch language
    _re.compile(r"\b(taking over|launching|introducing|now available|now live|coming soon|kicking off)\b", _re.IGNORECASE),
    # Acquisition / hire / partnership shoutout opener
    _re.compile(r"^Welcome\b.{0,40}\b(team|family|crew|aboard|home|on board)\b", _re.IGNORECASE),
    _re.compile(r"\b(thrilled|excited|proud)\s+to\s+(announce|welcome)\s+our\s+(acquisition|partnership|new|latest)", _re.IGNORECASE),
    # Hashtags in the hook (LinkedIn promo tell)
    _re.compile(r"#[A-Za-z][A-Za-z0-9_]{2,}"),
    # Leading emoji (event/launch signage)
    _re.compile(r"^\s*[\U0001F300-\U0001F9FF☀-➿\U0001F600-\U0001F64F\U0001F680-\U0001F6FF✀-➿✨\U0001F525]"),
    # Awards / recognition shoutout opener
    _re.compile(r"^\s*(Honored|Privileged|Grateful)\s+to\s+(be\s+)?(named|recognized|selected|featured)\b", _re.IGNORECASE),
]


def _is_promotional_hook(hook_text: str) -> bool:
    """Heuristic: True iff the hook matches any promotional pattern.
    Tested against the first ~200 chars of the hook only (LinkedIn
    pre-fold)."""
    if not hook_text:
        return False
    snippet = hook_text[:200]
    return any(p.search(snippet) for p in _PROMOTIONAL_HOOK_PATTERNS)


def _fetch_client_top_hooks(
    creator_username: str,
    top_n: int = 5,
    since_days: int | None = 21,
) -> list[dict]:
    """Top-engagement non-promotional hooks from THIS client's own
    published linkedin_posts. Over-pulls top_n*8 candidates by
    total_reactions then filters out promotional shapes (brand-promo,
    event-promo, awards shoutouts, "excited to announce" family) so
    the auto-injected precedent block doesn't anchor Stelle to the
    wrong success template.

    `since_days` (default 21): scope to recent posts only — what's
    actually landing RIGHT NOW for this creator, not all-time top
    which can surface stale viral moments. Pass None for all-time.

    For known Virio clients, an agency-start floor is enforced on top
    of `since_days`: pre-Virio posts are excluded regardless of
    `since_days` value. Without this guard, all-time fallbacks (or a
    long `since_days`) would surface the client's own pre-Virio
    promotional content as a "top hook" and anchor Stelle on the
    wrong success template — exactly how Heather's Mar-5 CONEXPO
    event-blast (1216rx, 924c) ended up dominating her precedent
    block before the Mar-30 agency-start cutover."""
    import os as _os
    import httpx as _httpx
    from datetime import datetime as _dt, timedelta as _td, timezone as _tz
    from backend.src.services.post_bundle import agency_start_iso
    url = _os.environ.get("AMPHOREUS_SUPABASE_URL", "").strip()
    key = _os.environ.get("AMPHOREUS_SUPABASE_KEY", "").strip()
    if not url or not key or not creator_username:
        return []
    OVER_PULL = max(top_n * 8, 30)
    params = {
        "select":            "provider_urn,hook,post_text,posted_at,total_reactions,total_comments",
        "creator_username":  f"eq.{creator_username}",
        "or":                "(is_company_post.is.null,is_company_post.eq.false)",
        "reshared_post_urn": "is.null",
        "post_text":         "not.is.null",
        "order":             "total_reactions.desc",
        "limit":             str(OVER_PULL),
    }
    # Effective floor: agency-start when known, else since_days fallback.
    # Agency-start is the EARLIEST point we want to surface — for known
    # clients (Heather, Mark, Sachil, etc.) it widens the window to
    # the full Virio-era voice. The 21-day since_days default is only
    # a fallback for clients we don't have an onboarding date for.
    # Earlier version used max() which gave us the more-restrictive
    # date and excluded Heather's best published posts (550rx Apr 9,
    # 883rx Apr 8, etc.) that landed in the Mar-30→Apr-16 window.
    floor_iso: str | None = None
    agency_iso = agency_start_iso(creator_username=creator_username)
    if agency_iso:
        floor_iso = f"{agency_iso}T00:00:00+00:00"
    elif since_days:
        floor_iso = (_dt.now(_tz.utc) - _td(days=since_days)).isoformat()
    if floor_iso:
        params["posted_at"] = f"gte.{floor_iso}"
    try:
        r = _httpx.get(
            f"{url}/rest/v1/linkedin_posts",
            params=params,
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
            timeout=15.0,
        )
        r.raise_for_status()
        rows = r.json() or []
    except Exception:
        return []
    # Dedupe by provider_urn AND by post_text first-300-chars (the
    # Jacquard mirror has duplicate scrapes for the same post — same
    # text body, distinct provider_urns. Heather's "Trimble best kept
    # secret" 919rx post is mirrored twice with different urns. URN-
    # only dedup misses these; content-prefix dedup catches them.)
    survivors: list[dict] = []
    seen_urns: set[str] = set()
    seen_text_prefixes: set[str] = set()
    for row in rows:
        urn = (row.get("provider_urn") or "").strip()
        if urn and urn in seen_urns:
            continue
        text_prefix = (row.get("post_text") or "")[:300].strip()
        if text_prefix and text_prefix in seen_text_prefixes:
            continue
        hook = (row.get("hook") or "").strip()
        if not hook:
            hook = (row.get("post_text") or "").split("\n", 1)[0][:200]
        if _is_promotional_hook(hook):
            continue
        if urn:
            seen_urns.add(urn)
        if text_prefix:
            seen_text_prefixes.add(text_prefix)
        survivors.append(row)
        if len(survivors) >= top_n:
            break
    # Fallback: if recency window had nothing non-promotional,
    # widen to all-time so the precedent block isn't empty.
    if not survivors and since_days is not None:
        return _fetch_client_top_hooks(creator_username, top_n=top_n, since_days=None)
    return survivors


def _build_precedent_block_for_hook(hook_text: str) -> str:
    """Build a TWO-section precedent block for Irontomb's user_message:

      1. CLIENT TOP HOOKS — this client's own top-5 by engagement
         (engagement-ranked, NOT similarity-to-draft). Anchors what
         actually lands for THIS specific audience. Surfaces shape
         divergence: if the draft is event-promo and the client's
         top-5 are all first-person specific-moment confessionals,
         Irontomb will flag the gap.

      2. SIMILAR BANK HOOKS — hybrid-scored top-3 cross-creator
         hooks semantically similar to the draft hook. Pulls in
         shape neighbors from outside the client's history. Excludes
         the client's own creator so this section doesn't double-
         count CLIENT TOP HOOKS.

    Returns '' on total failure (both sections empty) so the caller
    can degrade gracefully and not pass a precedent_block at all."""
    if not hook_text or not hook_text.strip():
        return ""

    parts: list[str] = []
    SINCE_DAYS = 21

    # Section 1: CLIENT RECENT TOP HOOKS (last 21d, non-promotional,
    # engagement-ranked). What's landing for THIS audience right now.
    creator = _resolve_client_creator_username()
    client_rows = _fetch_client_top_hooks(creator, top_n=5, since_days=SINCE_DAYS) if creator else []
    if client_rows:
        client_lines = []
        for r in client_rows:
            rx = r.get("total_reactions") or 0
            h = (r.get("hook") or "").strip() or (r.get("post_text") or "").split("\n", 1)[0][:160]
            h = h.replace("\n", " ").strip()
            client_lines.append(f"- {rx}rx — {h[:160]}")
        parts.append(
            f"# CLIENT TOP HOOKS — @{creator}, last {SINCE_DAYS}d, non-promotional, by reactions (what's landing for THIS audience right now):\n"
            + "\n".join(client_lines)
        )

    # Section 2: SIMILAR BANK HOOKS (semantic + hybrid score, exclude
    # client, scoped to recent so cross-creator signal reflects what's
    # working RIGHT NOW not a stale top-of-all-time list).
    try:
        args = {"query": hook_text.strip(), "k": 3, "since_days": SINCE_DAYS}
        if creator:
            args["exclude_creator"] = creator
        raw = _handle_search_hook(args)
        bank_data = json.loads(raw)
        bank_hooks = bank_data.get("hooks") or []
    except Exception:
        bank_hooks = []
    if bank_hooks:
        bank_lines = []
        for h in bank_hooks:
            sim = h.get("similarity") or 0.0
            rx  = h.get("total_reactions") or 0
            cu  = h.get("creator_username") or "?"
            ht  = h.get("hook_type") or "?"
            fa  = h.get("format_archetype") or "?"
            body = (h.get("hook") or "").replace("\n", " ").strip()
            bank_lines.append(
                f"- [{fa}/{ht}] @{cu} · sim={sim:.2f} · {rx}rx — {body[:160]}"
            )
        parts.append(
            f"# SIMILAR BANK HOOKS — cross-creator, last {SINCE_DAYS}d, semantic + hybrid-scored:\n"
            + "\n".join(bank_lines)
        )

    return "\n\n".join(parts)


server.register(
    name="search_hook",
    description=(
        "Semantic search over the LinkedIn post bank (Pinecone, 241k "
        "vectors, 1536-dim cosine). DIFFERENT queries return DIFFERENT "
        "hooks — vary your query to surface fresh patterns. Each "
        "result carries rich metadata (format_archetype, hook_type, "
        "topic_tags, target_persona, tone, engagement counts, "
        "is_outlier flag) so you can pre-filter for tone-fit without "
        "reading every body. Hook + creator + reaction counts are "
        "joined from the Jacquard mirror by URN.\n\n"
        "Args:\n"
        "  query (string, required): natural-language description of "
        "    the kind of hook you're looking for. Embedded via OpenAI "
        "    text-embedding-3-small.\n"
        "  creator_username (string, optional): scope to a single "
        "    creator's posts. Use 'THIS-CLIENT-USERNAME' to pull this "
        "    client's own historical hooks.\n"
        "  k (integer, optional, 1-30, default 10): how many hooks "
        "    to return.\n"
        "  exclude_creator (string, optional): omit this creator.\n"
        "  min_reactions (integer, optional): floor on reactions in "
        "    returned results.\n"
        "  since_days (integer, optional): only return hooks posted "
        "    within the last N days. Pass 21 to scope to recent "
        "    landed signal (what's working RIGHT NOW), or omit for "
        "    all-time top by similarity-weighted engagement."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "query":            {"type": "string"},
            "creator_username": {"type": "string"},
            "k":                {"type": "integer"},
            "exclude_creator":  {"type": "string"},
            "min_reactions":    {"type": "integer"},
            "since_days":       {"type": "integer"},
        },
        "required": ["query"],
    },
    handler=_handle_search_hook,
)




# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    if not _COMPANY:
        print("Error: STELLE_COMPANY env var not set", file=sys.stderr)
        sys.exit(1)
    _init_observations()
    server.run()
