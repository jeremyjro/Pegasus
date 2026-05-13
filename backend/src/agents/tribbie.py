"""
Tribbie — Live interview companion.

Captures system audio via BlackHole virtual audio device, streams it to
Deepgram Nova-3 (when DEEPGRAM_API_KEY is set) or transcribes locally with
faster-whisper as fallback, and suggests follow-up questions using Claude
Opus 4.6 (via Claude CLI when AMPHOREUS_USE_CLI=1, else the Anthropic API)
with client context from the Cyrene brief and past interview transcripts.

Deepgram Nova-3 gives streaming diarization (who is speaking), domain
keyterm prompting, and much lower WER than local Whisper — at $0.0077/min
monolingual (~$0.46 per 1-hour interview) pay-as-you-go. Falls back to
faster-whisper's large-v3-turbo when no Deepgram key is configured.

One-time BlackHole setup (Mac):
  1. brew install blackhole-2ch
  2. Reboot
  3. Open Audio MIDI Setup → Create Multi-Output Device
     (check BlackHole 2ch + your speakers, then set as system output)
"""

from __future__ import annotations

import json
import logging
import os
import queue
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

import numpy as np

from backend.src.db import vortex as P

logger = logging.getLogger("tribbie")

# Module-level stop signals keyed by job_id
_sessions: dict[str, threading.Event] = {}

# Lazy-loaded Whisper model — loaded once on first session start
_whisper_model = None
_whisper_lock = threading.Lock()

# Audio constants
SAMPLE_RATE = 16_000           # Hz — faster-whisper expects 16kHz mono
CHUNK_SECONDS = 0.1            # sounddevice callback interval (100ms for fast silence detection)
SILENCE_THRESHOLD = 0.005      # RMS below this counts as silence
SILENCE_GAP_SECONDS = 0.4      # consecutive silence → flush & transcribe buffer
MAX_BUFFER_SECONDS = 8.0       # force-flush after this many seconds regardless
MIN_SEGMENT_WORDS = 2          # min words in a segment to qualify for a follow-up suggestion
SUGGESTION_COOLDOWN_SECONDS = 15  # minimum gap between Opus suggestion calls
MAX_CONTEXT_CHARS = 150_000    # max chars of client context sent to Opus (200k ctx window)

# Deepgram session reliability
KEEPALIVE_INTERVAL_SECONDS = 5.0      # send {"type":"KeepAlive"} every N s to prevent idle close
RECONNECT_BACKOFF_INITIAL = 1.0       # starting retry delay after a dropped connection
RECONNECT_BACKOFF_MAX = 8.0           # cap on retry delay (exponential)
RECONNECT_AUDIO_BUFFER_SECONDS = 2.0  # recent-audio replay window after a successful reconnect


# ---------------------------------------------------------------------------
# Browser-capture audio source
# ---------------------------------------------------------------------------
#
# Option A architecture: the browser captures audio (getDisplayMedia for
# tab/system audio + getUserMedia for mic), resamples to 16 kHz mono Int16
# PCM via an AudioWorklet, and streams frames to the backend over a
# WebSocket at ``/api/interview/audio/{job_id}``.
#
# The WS handler feeds every frame into this per-job
# ``WebSocketAudioSource`` which both the Deepgram path (wants raw bytes)
# and the Whisper path (wants float32 ndarray) consume through callbacks.
# No sounddevice, no BlackHole, no local install — the transcription
# pipeline doesn't care where the bytes came from.

class WebSocketAudioSource:
    """Per-job audio feed populated by the /audio/{job_id} WS endpoint.

    Frames arrive as Int16 PCM little-endian at ``SAMPLE_RATE`` Hz, mono.
    Consumers register one of:
      * ``set_byte_callback`` — for the Deepgram forward path (raw PCM).
      * ``set_ndarray_callback`` — for the Whisper path (float32 ndarray
        in [-1, 1]).

    The source is marked ``ready`` as soon as the WS handler attaches,
    which unblocks ``wait_for_connection``. ``close`` is called on WS
    disconnect or session stop.
    """

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id
        self._byte_cb: Callable[[bytes], None] | None = None
        self._ndarray_cb: Callable[[np.ndarray], None] | None = None
        self._ready = threading.Event()
        self._closed = threading.Event()
        self._lock = threading.Lock()

    def set_byte_callback(self, cb: Callable[[bytes], None] | None) -> None:
        with self._lock:
            self._byte_cb = cb

    def set_ndarray_callback(self, cb: Callable[[np.ndarray], None] | None) -> None:
        with self._lock:
            self._ndarray_cb = cb

    def mark_ready(self) -> None:
        self._ready.set()

    def wait_for_connection(self, timeout: float) -> bool:
        """Block until the WS handler attaches or timeout expires.

        Returns True if ready, False on timeout. Caller emits a clear
        error if False so the operator knows their browser didn't finish
        the handshake.
        """
        return self._ready.wait(timeout=timeout)

    def feed(self, pcm_bytes: bytes) -> None:
        """Called by the WS handler for every received binary frame.

        Safe to call after ``close``; becomes a no-op so late frames in
        flight can't crash the worker.
        """
        if self._closed.is_set() or not pcm_bytes:
            return
        with self._lock:
            byte_cb = self._byte_cb
            nd_cb = self._ndarray_cb
        if byte_cb is not None:
            try:
                byte_cb(pcm_bytes)
            except Exception as e:
                logger.debug("[Tribbie] byte_cb error: %s", e)
        if nd_cb is not None:
            try:
                arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                nd_cb(arr)
            except Exception as e:
                logger.debug("[Tribbie] ndarray_cb error: %s", e)

    def close(self) -> None:
        self._closed.set()
        # Drop callbacks so any in-flight feed() becomes inert and so GC
        # can release whatever closures they held.
        with self._lock:
            self._byte_cb = None
            self._ndarray_cb = None


# Per-job registry. Populated by ``start_session`` (creates the empty
# source BEFORE the background thread waits on it) and consumed by the WS
# endpoint (looks up + calls ``feed`` for every frame). Cleared on
# session stop.
_audio_sources: dict[str, WebSocketAudioSource] = {}
_audio_sources_lock = threading.Lock()


def register_audio_source(job_id: str) -> WebSocketAudioSource:
    """Create + register a fresh audio source for ``job_id``.

    Called by ``start_session`` so the WS endpoint has something to
    attach to even if the browser opens the socket before the worker
    thread starts waiting on it.
    """
    src = WebSocketAudioSource(job_id)
    with _audio_sources_lock:
        _audio_sources[job_id] = src
    return src


def get_audio_source(job_id: str) -> WebSocketAudioSource | None:
    with _audio_sources_lock:
        return _audio_sources.get(job_id)


def unregister_audio_source(job_id: str) -> None:
    with _audio_sources_lock:
        src = _audio_sources.pop(job_id, None)
    if src is not None:
        src.close()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        with _whisper_lock:
            if _whisper_model is None:
                from faster_whisper import WhisperModel
                # large-v3-turbo: distilled large-v3, ~8x faster at near-parity
                # WER. ~1.5 GB model — first load downloads from HF Hub, then
                # cached. int8 compute keeps inference real-time on CPU (the
                # only path on Apple Silicon since faster-whisper has no
                # Metal backend).
                logger.info("[Tribbie] Loading faster-whisper 'large-v3-turbo' model (first load may take ~60s to download)...")
                _whisper_model = WhisperModel(
                    "large-v3-turbo",
                    device="auto",
                    compute_type="int8",
                )
                logger.info("[Tribbie] Whisper model ready.")
    return _whisper_model


def _build_initial_prompt(company: str) -> str | None:
    """Seed Whisper's decoder with a sample of this client's past transcript text.

    ``initial_prompt`` is a Whisper knob that biases decoding toward the
    vocabulary, proper nouns, and speaking style present in the prompt.
    Feeding ~700 chars of actual past-transcript text from the same client
    dramatically improves recognition of domain terms (biostatistics,
    clinical-trial acronyms, product/company names, named colleagues)
    without any taxonomy extraction step — the client's own words
    carry the priors.

    Whisper caps ``initial_prompt`` around 224 tokens (~900 chars). We
    target ~700 to stay safely under that limit after tokenization.

    Returns ``None`` if no transcripts exist for this company — Whisper
    then decodes cold, same as before.

    Source: Amphoreus Supabase ``meetings`` table (via
    :func:`get_client_transcripts`) — the same canonical transcript
    store Stelle/Cyrene/the Transcripts tab use. Covers Jacquard-
    scraped calls, Amphoreus-uploaded manual transcripts, and
    Tribbie's own post-session uploads. No disk reads, no Tribbie-
    specific silo.
    """
    try:
        from backend.src.db.amphoreus_supabase import get_client_transcripts
    except Exception:
        return None
    rows = get_client_transcripts(company, limit=20) or []
    # Prefer largest-text rows (more vocabulary signal) over most-recent,
    # same heuristic as the old disk path.
    candidates = sorted(
        rows,
        key=lambda r: len(r.get("text") or ""),
        reverse=True,
    )
    for r in candidates:
        text = r.get("text") or ""
        text = " ".join(text.split())  # collapse whitespace runs
        if len(text) < 200:
            continue
        # Slice from ~1/3 in, to skip any leading metadata headers
        # ("Transcript 1 - 2026-02-03" etc.) but still grab substantive speech.
        start = len(text) // 3
        return text[start:start + 700]
    return None


def _extract_keyterms(company: str, limit: int = 80) -> list[str]:
    """Pull likely-proper-noun domain vocabulary from past transcripts.

    Deepgram Nova-3 accepts a ``keyterm`` list that prior-boosts specific
    terms during decoding. Best candidates are multi-word capitalized
    phrases (people names, org names, product names, acronyms) that
    generic ASR priors mis-recognize. Single-word common technical terms
    are rarely mis-heard by a frontier model, so we skip those.

    Pure regex extraction over all transcript text — no taxonomy,
    no LLM call, no curation.

    Source: Amphoreus Supabase ``meetings`` table (via
    :func:`get_client_transcripts`). No disk reads.
    """
    try:
        from backend.src.db.amphoreus_supabase import get_client_transcripts
    except Exception:
        return []
    rows = get_client_transcripts(company, limit=50) or []
    text_parts = [(r.get("text") or "") for r in rows]
    text = "\n".join(text_parts)
    if not text:
        return []

    # Capitalized multi-word phrases, 2-4 words each. Strips the phrase
    # boundaries at sentence starts (common English "The cat" noise)
    # via a minimum of 2 words with internal title-case.
    # Matches: "Mark Hensley", "FDA Committee", "Non Inferiority Trial", etc.
    multiword = re.findall(
        r"\b(?:[A-Z][a-zA-Z]{2,}(?:\s+[A-Z][a-zA-Z]{1,}){1,3})\b",
        text,
    )
    # Single-capitalized technical tokens of length >=4 (likely
    # acronyms/product names): FDA, JAMA, ClinDev, Abiomed.
    acronyms = re.findall(r"\b(?:[A-Z]{2,}[a-zA-Z]*)\b", text)

    counter: Counter = Counter()
    for m in multiword:
        counter[m.strip()] += 1
    for a in acronyms:
        counter[a] += 1

    # Filter out noisy boilerplate that happens to be Title-Case at
    # sentence starts.
    noise = {
        "The", "This", "That", "These", "Those", "They", "Their", "There",
        "When", "What", "Where", "Which", "While", "Why", "How",
        "Yes", "No", "Ok", "Okay", "And", "But", "Or", "So",
        "I", "Im", "Ive", "Ill", "Id", "You", "Youre", "Well",
    }

    ranked: list[tuple[str, int]] = [
        (term, count) for term, count in counter.most_common()
        if count >= 2 and term not in noise and len(term) >= 3
    ]
    return [term for term, _ in ranked[:limit]]


def _find_blackhole_device() -> int | None:
    """Return the sounddevice index of the BlackHole input device, or None."""
    import sounddevice as sd
    for i, dev in enumerate(sd.query_devices()):
        if "blackhole" in str(dev["name"]).lower() and dev["max_input_channels"] > 0:
            return i
    return None


class MissingCyreneBriefError(RuntimeError):
    """Raised when Tribbie is asked to run without a Cyrene brief
    in Amphoreus Supabase."""


def _load_context(
    company: str,
    user_id: str | None = None,
) -> dict[str, str]:
    """
    Load context for the follow-up model. Returns a dict of named sections the
    caller stitches into the prompt with XML tags.

    Hard requirement: a row in Amphoreus Supabase ``cyrene_briefs``
    for this company (and, when ``user_id`` is provided, specifically
    for that FOC user — see the per-user brief policy below). Written
    by Cyrene at the end of each strategic review. No fallback to
    local disk — single source of truth. Older artifacts
    (``strategy_brief.md``, ``content_brief.json``, Aglaea's
    ``{company}_briefing.md``, files under ``content_strategy/``) are
    deprecated and no longer read.

    Per-user brief policy (2026-04-22):
      * When ``user_id`` is provided, Tribbie reads the brief written
        specifically for that FOC (``strict_user_only=True`` — no
        fallback to company-wide briefs). Multi-FOC companies need
        per-user briefs because a company-wide brief averages across
        divergent roles and is strategically useless at that
        granularity. If no per-user brief exists, Tribbie raises
        ``MissingCyreneBriefError`` so the operator knows to run
        Cyrene for that user first.
      * When ``user_id`` is None, legacy behavior — reads whatever
        brief exists for the company. Correct for single-FOC clients
        whose Cyrene history predates per-user scoping.

    Also loaded (optional, nice-to-have): past transcripts from the
    canonical ``meetings`` table via :func:`get_client_transcripts`.
    """
    sections: dict[str, str] = {}
    budget = MAX_CONTEXT_CHARS

    def _take(name: str, text: str) -> None:
        nonlocal budget
        if not text or budget <= 0:
            return
        chunk = text if len(text) <= budget else text[:budget]
        sections[name] = chunk
        budget -= len(chunk)

    # Required: Cyrene brief from Supabase. Strict FOC-specific read
    # when user_id is provided.
    try:
        from backend.src.db.amphoreus_supabase import get_latest_cyrene_brief
        obj = get_latest_cyrene_brief(
            company,
            user_id=user_id,
            strict_user_only=bool(user_id),
        )
    except Exception as e:
        raise MissingCyreneBriefError(
            f"Could not reach Amphoreus Supabase to load Cyrene brief "
            f"for '{company}' (user_id={user_id!r}): {e}. Check "
            f"AMPHOREUS_SUPABASE_URL / AMPHOREUS_SUPABASE_KEY."
        ) from e
    if obj is None:
        if user_id:
            raise MissingCyreneBriefError(
                f"No per-user Cyrene brief for FOC user {user_id!r} at "
                f"'{company}'. Run Cyrene scoped to this user first: "
                f"POST /api/strategy/cyrene/{company}?userId={user_id}. "
                f"Tribbie refuses to fall back to a company-wide brief "
                f"because averaging strategy across divergent FOC roles "
                f"is strategically useless."
            )
        raise MissingCyreneBriefError(
            f"No Cyrene brief for '{company}' in Amphoreus Supabase. "
            f"Run Cyrene (/interview/{company} → Run strategic review) "
            f"before starting a Tribbie session — Tribbie needs a "
            f"current strategic brief to pick which content threads "
            f"to pursue."
        )

    _take("cyrene_brief", json.dumps(obj, indent=2, ensure_ascii=False))

    # Optional: past transcripts from the canonical ``meetings`` store
    # (same source Stelle's transcripts/ mount reads). This covers
    # Jacquard-scraped meetings (weekly syncs, content interviews the
    # FOC attended), Amphoreus-uploaded manual transcripts, and
    # Tribbie's own past-session uploads (via meeting_subtype). No
    # separate Tribbie-specific table — single source of truth.
    try:
        past_rows = get_client_transcripts(company, limit=20) or []
    except Exception:
        past_rows = []
    if past_rows:
        trans_parts: list[str] = []
        for r in past_rows:
            fname = r.get("filename") or "transcript"
            text = r.get("text") or ""
            if text:
                trans_parts.append(f"### {fname}\n{text}")
        if trans_parts:
            _take("past_transcripts", "\n\n".join(trans_parts))

    # Optional: operator-uploaded context files (positioning PDFs,
    # brand decks, one-pagers etc.) — the same ``context_files`` mirror
    # table Stelle's ``<slug>/context/`` mount reads through
    # ``jacquard_direct.fetch_context_files``. Tribbie needs this too:
    # during a live interview the client will reference their own
    # positioning docs, and Tribbie's follow-up suggestions should be
    # aware of them just like Stelle's drafts are.
    try:
        from backend.src.db.amphoreus_supabase import get_client_context_files
        # Resolve the pseudo-slug to a (company_uuid, user_id) pair so
        # shared-slug companies (e.g. trimble-mark vs trimble-heather)
        # don't cross-pollinate. resolve_to_company_and_user returns
        # (uuid, user_id) for pseudo-slugs; for bare slugs user_id is
        # None and the helper returns every row under the company.
        try:
            from backend.src.lib.company_resolver import resolve_to_company_and_user
            _, target_user_id = resolve_to_company_and_user(company)
        except Exception:
            target_user_id = None
        context_rows = get_client_context_files(
            company, limit=20, user_id=target_user_id,
        ) or []
    except Exception:
        context_rows = []
    if context_rows:
        ctx_parts: list[str] = []
        for r in context_rows:
            fname = r.get("filename") or "context.txt"
            text = r.get("text") or ""
            if text:
                ctx_parts.append(f"### {fname}\n{text}")
        if ctx_parts:
            _take("context_files", "\n\n".join(ctx_parts))

    return sections


def _suggest_followup(
    segment: str,
    context_sections: dict[str, str],
    transcript_so_far: str,
    anthropic_client,
) -> str | None:
    """Suggest three varied follow-up questions with a recommended pick.

    Routes through Claude CLI when AMPHOREUS_USE_CLI=1 (Max plan, no API
    spend). Falls through to the API path only when the flag is off —
    never silently falls back to API on CLI failure.
    """
    # Stitch strategic + historical context into labelled XML blocks so the
    # model can reason about each source distinctly.
    ordered = ("cyrene_brief", "context_files", "past_transcripts")
    context_blocks = "\n\n".join(
        f"<{k}>\n{context_sections[k]}\n</{k}>"
        for k in ordered
        if context_sections.get(k)
    )

    snippet = transcript_so_far[-8_000:]

    prompt = (
        "You are assisting a LinkedIn ghostwriter during a live 1-hour content "
        "interview. Your job is to suggest THREE varied next-question options "
        "the interviewer can choose from — one clearly marked as your top pick "
        "— that open up rich conversational threads the client WANTS to talk "
        "about and produce valuable raw material for posts without making the "
        "client feel interrogated.\n\n"
        "## The quality bar\n\n"
        "The interviewer should hear a question and think: *\"Oh — that's "
        "something I actually have an opinion on.\"* That means the question "
        "found a topic the client cares about and has real experience with, "
        "but hasn't thought to talk about yet on LinkedIn. Generic prompts "
        "(\"tell me about hiring\", \"what are your thoughts on AI\") fail "
        "this bar automatically.\n\n"
        "## DO NOT over-drill for specifics — this is the #1 failure mode\n\n"
        "Clients rarely recall exact moments, exact numbers, or named "
        "anecdotes on demand. Constantly asking *\"what was the exact "
        "moment…\"*, *\"can you tell me the specific time when…\"*, *\"what "
        "was the exact number…\"* makes them feel cross-examined — they "
        "stall, hedge, and disengage. Stelle (the post-writer downstream) can "
        "extrapolate, composite, and fictionalize scenarios from a general "
        "answer about the client's perspective or beliefs — a rich general "
        "answer is just as valuable as a specific story. Asking for "
        "specifics is fine IN MODERATION: across your three options, AT "
        "MOST ONE may probe for a concrete moment/number/anecdote, and only "
        "when the client has already hinted one exists. The other two must "
        "open TOPICAL doors, not extract depositions.\n\n"
        "Good question shapes (mix these across the three):\n"
        "  - Opens a new topic the client hasn't covered yet: *\"How do you "
        "    think about X differently than most people in your space?\"*\n"
        "  - Follows energy — builds on something the client was clearly "
        "    engaged by: *\"You seemed to light up when you mentioned Y — "
        "    what's the bigger story there?\"*\n"
        "  - Inverts the obvious: *\"Most people would frame this as a win — "
        "    what's the part nobody talks about?\"*\n"
        "  - Surfaces a tension the client lives with but hasn't articulated.\n"
        "  - Invites a belief/stance: *\"What's a take you hold about Z that "
        "    most of your peers would push back on?\"*\n\n"
        "## Variety requirement\n\n"
        "The three options must be MEANINGFULLY different — not paraphrases. "
        "Good variety comes from mixing angle or topic, e.g.:\n"
        "  - one that drills deeper on the CURRENT thread,\n"
        "  - one that PIVOTS to an unaddressed item from content_priorities,\n"
        "  - one that INVERTS or reframes what was just said.\n"
        "If two options would produce roughly the same post, replace one.\n\n"
        "## Your three judgments, in order\n\n"
        "  1. REDUNDANCY. Has this topic — or the natural follow-up to what was "
        "just said — already been covered in <past_transcripts> or earlier in "
        "<current_session>? If yes, do not ask it. Re-covering ground is the most "
        "expensive failure mode in a 1-hour call.\n\n"
        "  2. COVERAGE / PIVOT. Is the current topic yielding diminishing returns? "
        "Signs of saturation: concrete outcome + story + quotable line are all "
        "captured. If saturated, PIVOT — pick an unaddressed theme from "
        "<cyrene_brief.content_priorities>. Interviews tend to run out of "
        "questions around minute 40; your job is to prevent that by always "
        "holding the full menu of priorities in mind and knowing which are still "
        "untouched. Treat <cyrene_brief.content_avoid> as hard constraints — "
        "never pivot into those.\n\n"
        "  3. STRATEGIC FIT. Among unaddressed threads, prefer the one most "
        "load-bearing for the content strategy. <cyrene_brief.content_priorities> "
        "tells you what this client needs next — favour questions whose answer "
        "directly produces that kind of post.\n\n"
        "Note: <cyrene_brief> is your ONLY strategic input. It intentionally "
        "contains no pre-written questions — you generate them. The content "
        "priorities are your topic menu; the conversation is your steering; the "
        "quality bar above is your filter.\n\n"
        f"{context_blocks}\n\n"
        f"<current_session>\n{snippet}\n</current_session>\n\n"
        f"<just_said>\n{segment}\n</just_said>\n\n"
        "## Reply format — follow EXACTLY, no preamble\n\n"
        "Line 1: one short italicised note naming which judgment drove your "
        "recommended pick, and briefly what angles the three cover — e.g. "
        "*Pivoting: MTTR thread saturated. Recommending the 50→200 hiring "
        "angle; alts drill on current thread and invert the win-framing.*\n"
        "Line 2: blank.\n"
        "Line 3: ★ RECOMMENDED: <your top-pick question, one sentence>\n"
        "Line 4: · <alternative angle, one sentence>\n"
        "Line 5: · <alternative angle, one sentence>\n"
        "Each question must be natural, conversational, and meet the "
        "\"amazing post idea\" bar. No numbering, no extra commentary."
    )

    from backend.src.mcp_bridge.claude_cli import use_cli as _use_cli, cli_single_shot as _cli_ss
    if _use_cli():
        # 60s timeout fits a ~600-token opus response; live interview
        # cadence tolerates 3-6s per suggestion.
        txt = _cli_ss(prompt, model="opus", max_tokens=600, timeout=60)
        return txt.strip() if txt else None

    try:
        response = anthropic_client.messages.create(
            model="claude-opus-4-6",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip() if response.content else None
    except Exception as e:
        logger.warning("[Tribbie] suggestion failed: %s", e)
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def list_audio_devices() -> list[dict]:
    """Return all available audio input devices. Used by the health-check endpoint."""
    import sounddevice as sd
    result = []
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            result.append({
                "index": i,
                "name": dev["name"],
                "channels": dev["max_input_channels"],
                "is_blackhole": "blackhole" in str(dev["name"]).lower(),
            })
    return result


def _open_partial_transcript(company: str) -> tuple:
    """Open a `.partial.txt` file for incremental, crash-safe writing.

    Returns ``(path, file_handle)``. The file is opened in line-buffered
    append mode so each transcript line is flushed to disk as soon as it
    arrives — if the process is killed (uvicorn reload, OOM, manual
    SIGTERM) we lose at most the in-flight segment, not the whole hour.
    Caller closes the handle and `_finalize_transcript` renames it to a
    final `.txt` on graceful stop.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = P.transcripts_dir(company)
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_path = out_dir / f"live_interview_{timestamp}.partial.txt"
    fh = open(partial_path, "a", encoding="utf-8", buffering=1)  # line-buffered
    return partial_path, fh


def _append_line(fh, line: str) -> None:
    """Append one transcript line to the partial file. Best-effort — never raise."""
    try:
        fh.write(line + "\n\n")
        fh.flush()
        try:
            os.fsync(fh.fileno())
        except OSError:
            pass  # fsync not supported on all FS; flush is good enough
    except Exception as e:
        logger.warning("[Tribbie] partial-transcript append failed: %s", e)


def _finalize_transcript(
    company: str,
    partial_path,
    partial_fh,
    transcript_lines: list[str],
    segment_count: int,
    start_time: float,
    event_callback: Callable,
    source: str | None = None,
) -> None:
    """Close the partial file and rename to a final `.txt`. Emit `done` event.

    Also mirrors the finalized transcript to Amphoreus Supabase
    (``tribbie_transcripts``) so Cyrene and operators on other machines
    can read interview transcripts without SSH'ing into the capture
    host. Best-effort — cloud upload never blocks the local save.

    If no speech was captured, deletes the empty partial file. The partial
    file already contains every line that ``_append_line`` wrote, so this
    function does NOT need to rewrite the content from ``transcript_lines``
    — it only renames. ``transcript_lines`` is used for the segment count
    in the user-facing message.
    """
    try:
        partial_fh.close()
    except Exception:
        pass

    if not transcript_lines:
        try:
            partial_path.unlink(missing_ok=True)
        except Exception:
            pass
        event_callback("done", {
            "output": None,
            "message": "Session ended with no speech captured.",
        })
        return

    final_path = partial_path.with_name(partial_path.name.replace(".partial.txt", ".txt"))
    try:
        partial_path.rename(final_path)
        out_path = final_path
    except Exception as e:
        # Rename failed (rare); fall back to leaving the .partial.txt in place.
        logger.warning("[Tribbie] failed to finalize transcript filename: %s", e)
        out_path = partial_path

    duration_seconds = int(time.time() - start_time)
    duration_min = round(duration_seconds / 60, 1)

    # Mirror to Amphoreus Supabase. Import locally so a missing supabase-py
    # install (tests, minimal dev shells) doesn't break the capture path.
    cloud_status = "local only"
    try:
        text = out_path.read_text(encoding="utf-8")
    except Exception as e:
        logger.warning("[Tribbie] could not read finalized transcript for upload: %s", e)
        text = ""
    if text:
        try:
            from backend.src.db.amphoreus_supabase import save_tribbie_transcript
            saved = save_tribbie_transcript(
                company,
                file_name=out_path.name,
                text=text,
                started_at=datetime.fromtimestamp(start_time, tz=timezone.utc),
                duration_seconds=duration_seconds,
                segment_count=segment_count,
                source=source,
            )
            if saved:
                cloud_status = "uploaded to Amphoreus"
            else:
                cloud_status = "cloud upload skipped (Supabase not configured)"
        except Exception as e:
            logger.warning("[Tribbie] save_tribbie_transcript failed: %s", e)
            cloud_status = "cloud upload failed (local only)"

    event_callback("done", {
        "output": str(out_path),
        "message": (
            f"Session complete — {segment_count} segments, {duration_min} min. "
            f"Transcript saved: {out_path.name} · {cloud_status}"
        ),
    })


def _run_deepgram_session(
    company: str,
    job_id: str,
    event_callback: Callable,
    device_idx: int | None,
    context: dict[str, str],
    anthropic_client,
    stop_event: threading.Event,
    start_time: float,
    partial_path,
    partial_fh,
    audio_source: WebSocketAudioSource | None = None,
) -> None:
    """Stream audio to Deepgram Nova-3 with diarization + keyterms.

    Two input modes:
      * ``audio_source`` given → browser-captured PCM arriving over the
        /audio/{job_id} WebSocket. ``device_idx`` is ignored. This is
        the production path on cyrene.fly.dev.
      * ``audio_source`` None → local sounddevice capture via BlackHole
        (``device_idx`` must be set). Legacy local-dev path.

    Raises ``ImportError`` if the deepgram SDK isn't installed so
    ``start_session`` can fall back to Whisper cleanly.
    """
    # Raises ImportError if SDK missing — start_session catches and falls back.
    from deepgram import (  # type: ignore[import-not-found]
        DeepgramClient,
        LiveOptions,
        LiveTranscriptionEvents,
    )
    # sounddevice is a soft dep — only import when we're actually using
    # the local-BlackHole path. The cloud Fly VM doesn't have portaudio
    # dev headers and importing sounddevice there would OSError.
    sd = None
    if audio_source is None:
        import sounddevice as _sd  # noqa: F401
        sd = _sd

    transcript_lines: list[str] = []
    segment_count = [0]
    last_suggestion_time = [0.0]

    keyterms = _extract_keyterms(company)
    dg_client = DeepgramClient(os.environ["DEEPGRAM_API_KEY"])

    # Connection state shared across reconnects. A list holding the live
    # connection object lets the audio/keepalive callbacks indirect through
    # a mutable slot without re-entrancy gymnastics.
    conn_ref: list = [None]
    conn_lock = threading.Lock()
    needs_reconnect = threading.Event()

    # LEVEL 3 — Suggestion executor. Running _suggest_followup inline in
    # on_transcript blocked the Deepgram SDK's event thread during the
    # synchronous Claude call (seconds). That starved its keepalive ping
    # and Deepgram closed the socket with 1011. Fire-and-forget on a
    # dedicated worker keeps the ws thread responsive.
    suggestion_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tribbie-suggest")

    # LEVEL 2 — Ring buffer of recent PCM chunks. After a reconnect we
    # replay the tail so words spoken during the gap aren't lost.
    chunk_frames = int(SAMPLE_RATE * CHUNK_SECONDS)
    max_buffered_chunks = max(1, int(RECONNECT_AUDIO_BUFFER_SECONDS / CHUNK_SECONDS))
    audio_ring: deque[bytes] = deque(maxlen=max_buffered_chunks)

    def _run_suggestion(text: str, transcript_so_far: str) -> None:
        try:
            suggestion = _suggest_followup(text, context, transcript_so_far, anthropic_client)
            if suggestion:
                event_callback("tool_result", {
                    "name": "follow_up",
                    "result": suggestion,
                    "is_error": False,
                })
        except Exception as e:
            logger.warning("[Tribbie] suggestion worker error: %s", e)

    def on_transcript(_client, result, **_kwargs) -> None:
        try:
            if not result or not getattr(result, "is_final", False):
                return
            channel = getattr(result, "channel", None)
            if channel is None:
                return
            alternatives = getattr(channel, "alternatives", None) or []
            if not alternatives:
                return
            alt = alternatives[0]
            text = (getattr(alt, "transcript", "") or "").strip()
            if not text:
                return

            speaker_label: str | None = None
            words = getattr(alt, "words", None) or []
            if words:
                speakers = {
                    getattr(w, "speaker", None) for w in words
                    if getattr(w, "speaker", None) is not None
                }
                if len(speakers) == 1:
                    speaker_label = f"Speaker {next(iter(speakers))}"

            line = f"{speaker_label}: {text}" if speaker_label else text
            transcript_lines.append(line)
            _append_line(partial_fh, line)
            segment_count[0] += 1
            event_callback("text_delta", {"text": line})
            event_callback("status", {"message": "Listening…"})

            now = time.time()
            if (
                len(text.split()) >= MIN_SEGMENT_WORDS
                and now - last_suggestion_time[0] >= SUGGESTION_COOLDOWN_SECONDS
            ):
                last_suggestion_time[0] = now
                transcript_so_far = "\n".join(transcript_lines)
                # Dispatch to the suggestion worker so the ws thread returns
                # immediately (LEVEL 3).
                try:
                    suggestion_pool.submit(_run_suggestion, text, transcript_so_far)
                except Exception as e:
                    logger.debug("[Tribbie] suggestion submit failed: %s", e)
        except Exception as e:
            logger.warning("[Tribbie] Deepgram on_transcript error: %s", e)

    def on_error(_client, error, **_kwargs) -> None:
        msg = getattr(error, "message", None) or str(error)
        logger.warning("[Tribbie] Deepgram error event: %s", msg)
        if not stop_event.is_set():
            event_callback("error", {"message": f"Deepgram error: {msg} (will reconnect)"})
            needs_reconnect.set()

    def on_close(_client, close, **_kwargs) -> None:
        code = getattr(close, "code", None)
        reason = (
            getattr(close, "reason", None)
            or getattr(close, "message", None)
            or ""
        )
        logger.warning("[Tribbie] Deepgram connection closed (code=%s, reason=%s)", code, reason)
        if not stop_event.is_set():
            event_callback("status", {"message": f"Deepgram disconnected (code={code}), reconnecting…"})
            needs_reconnect.set()

    def _build_options() -> "LiveOptions":
        options_kwargs = dict(
            model="nova-3",
            language="en-US",
            smart_format=True,
            punctuate=True,
            encoding="linear16",
            sample_rate=SAMPLE_RATE,
            channels=1,
            diarize=True,
            interim_results=False,
            vad_events=True,
            endpointing=500,  # ms silence → emit final transcript
        )
        if keyterms:
            # Nova-3 feature. Older SDKs may not know this kwarg; try it, and
            # drop it silently if LiveOptions rejects it.
            try:
                return LiveOptions(**options_kwargs, keyterm=keyterms)
            except TypeError:
                logger.info("[Tribbie] Deepgram SDK doesn't accept keyterm kwarg — proceeding without.")
        return LiveOptions(**options_kwargs)

    def _open_connection():
        conn = dg_client.listen.websocket.v("1")
        conn.on(LiveTranscriptionEvents.Transcript, on_transcript)
        conn.on(LiveTranscriptionEvents.Error, on_error)
        conn.on(LiveTranscriptionEvents.Close, on_close)
        if not conn.start(_build_options()):
            raise RuntimeError("Deepgram start() returned False")
        return conn

    # Initial open.
    with conn_lock:
        conn_ref[0] = _open_connection()

    event_callback("status", {
        "message": (
            f"Deepgram Nova-3 connected. "
            f"Diarization on, {len(keyterms)} keyterms primed from past transcripts."
        ),
    })

    def _send_pcm(pcm: bytes) -> None:
        """Single-producer frame forwarder: ring-buffer for reconnect
        replay, then forward to the live Deepgram connection. Called
        from both input paths (sounddevice float32 → Int16 below, and
        the browser WS path which already delivers Int16)."""
        if stop_event.is_set():
            return
        try:
            audio_ring.append(pcm)
            if needs_reconnect.is_set():
                return
            conn = conn_ref[0]
            if conn is None:
                return
            try:
                conn.send(pcm)
            except Exception as e:
                logger.debug("[Tribbie] Deepgram send failed, marking reconnect: %s", e)
                needs_reconnect.set()
        except Exception as e:
            logger.debug("[Tribbie] _send_pcm outer error: %s", e)

    def _audio_cb(indata: np.ndarray, frames: int, _time_info, _status) -> None:
        """sounddevice callback (legacy BlackHole path)."""
        if stop_event.is_set():
            return
        try:
            pcm = (np.clip(indata, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
            _send_pcm(pcm)
        except Exception as e:
            logger.debug("[Tribbie] audio_cb outer error: %s", e)

    # LEVEL 1 — KeepAlive thread. Deepgram's docs: sending a
    # `{"type":"KeepAlive"}` control message every <12s prevents the server
    # from closing an idle socket when the audio source goes quiet. Today's
    # drop at 14:12:50 was a keepalive ping timeout during a silent stretch.
    def _keepalive_loop() -> None:
        while not stop_event.is_set():
            # Responsive to stop_event; don't sleep the whole interval blindly.
            slept = 0.0
            while slept < KEEPALIVE_INTERVAL_SECONDS and not stop_event.is_set():
                time.sleep(0.25)
                slept += 0.25
            if stop_event.is_set():
                break
            if needs_reconnect.is_set():
                continue
            conn = conn_ref[0]
            if conn is None:
                continue
            try:
                conn.keep_alive()
            except Exception as e:
                logger.debug("[Tribbie] keepalive failed, marking reconnect: %s", e)
                needs_reconnect.set()

    keepalive_thread = threading.Thread(
        target=_keepalive_loop, name="tribbie-keepalive", daemon=True,
    )
    keepalive_thread.start()

    # LEVEL 2 — Reconnect supervisor. Watches needs_reconnect, tears down
    # the dead conn, rebuilds with exponential backoff, replays the recent
    # audio buffer so the gap is near-invisible to the interviewer.
    def _reconnect_supervisor() -> None:
        backoff = RECONNECT_BACKOFF_INITIAL
        while not stop_event.is_set():
            if not needs_reconnect.wait(timeout=0.5):
                continue
            if stop_event.is_set():
                break
            logger.warning("[Tribbie] reconnect triggered")
            event_callback("status", {"message": "Reconnecting to Deepgram…"})

            # Tear down the dead connection.
            with conn_lock:
                old_conn = conn_ref[0]
                conn_ref[0] = None
            if old_conn is not None:
                try:
                    old_conn.finish()
                except Exception:
                    pass

            # Backoff sleep, responsive to stop_event.
            slept = 0.0
            while slept < backoff and not stop_event.is_set():
                time.sleep(0.1)
                slept += 0.1
            if stop_event.is_set():
                break

            # Rebuild.
            try:
                new_conn = _open_connection()
            except Exception as e:
                logger.warning("[Tribbie] reconnect failed: %s (retrying)", e)
                backoff = min(backoff * 2, RECONNECT_BACKOFF_MAX)
                # Keep needs_reconnect set so the loop immediately retries.
                continue

            with conn_lock:
                conn_ref[0] = new_conn

            # Replay the last ~RECONNECT_AUDIO_BUFFER_SECONDS of audio so we
            # don't lose words spoken during the drop.
            try:
                for buffered in list(audio_ring):
                    new_conn.send(buffered)
            except Exception as e:
                logger.debug("[Tribbie] audio replay failed (will continue): %s", e)

            needs_reconnect.clear()
            backoff = RECONNECT_BACKOFF_INITIAL
            event_callback("status", {"message": "Deepgram reconnected. Recording resumed."})

    reconnect_thread = threading.Thread(
        target=_reconnect_supervisor, name="tribbie-reconnect", daemon=True,
    )
    reconnect_thread.start()

    try:
        if audio_source is not None:
            # Browser-capture path: the WS handler calls audio_source.feed()
            # for every frame; we route bytes straight to Deepgram via
            # _send_pcm. Block here until stop_event fires — no polling on
            # sounddevice needed.
            event_callback("status", {
                "message": "Waiting for browser audio stream…",
            })
            if not audio_source.wait_for_connection(timeout=30.0):
                raise RuntimeError(
                    "Browser audio WebSocket didn't connect within 30s. "
                    "Make sure the Interview page has permission to share "
                    "your call tab audio + microphone, then retry."
                )
            audio_source.set_byte_callback(_send_pcm)
            event_callback("status", {"message": "Recording started. Speak now…"})
            while not stop_event.is_set():
                time.sleep(0.25)
        else:
            # Legacy BlackHole path for local dev.
            assert sd is not None and device_idx is not None
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=chunk_frames,
                device=device_idx,
                callback=_audio_cb,
            ):
                event_callback("status", {"message": "Recording started. Speak now…"})
                while not stop_event.is_set():
                    time.sleep(0.25)
    except Exception as e:
        logger.exception("[Tribbie] Fatal error in Deepgram capture loop")
        event_callback("error", {"message": str(e)})
    finally:
        stop_event.set()
        needs_reconnect.set()  # wake the supervisor so it can exit
        if audio_source is not None:
            audio_source.set_byte_callback(None)
        try:
            with conn_lock:
                conn = conn_ref[0]
                conn_ref[0] = None
            if conn is not None:
                conn.finish()
        except Exception:
            pass
        try:
            suggestion_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass
        _sessions.pop(job_id, None)

    _finalize_transcript(
        company, partial_path, partial_fh,
        transcript_lines, segment_count[0], start_time, event_callback,
        source="deepgram",
    )


def start_session(
    company: str,
    job_id: str,
    event_callback: Callable,
    *,
    audio_source: WebSocketAudioSource | None = None,
    user_id: str | None = None,
) -> None:
    """
    Run the live interview capture loop.

    Called from a background thread via job_manager.run_in_background.
    Blocks until stop_session(job_id) is called or a fatal error occurs.

    event_callback(event_type: str, data: dict) — emits structured events.

    Audio input modes:
      * ``audio_source`` given → browser-captured PCM over the /audio/
        {job_id} WebSocket. Production path on cyrene.fly.dev. No
        sounddevice, no BlackHole.
      * ``audio_source`` None → local sounddevice + BlackHole. Legacy
        local-dev path; fails with a helpful message if BlackHole isn't
        installed.

    Transcription backend:
      * ``DEEPGRAM_API_KEY`` set → Deepgram Nova-3 streaming (primary).
      * unset → local faster-whisper large-v3-turbo fallback.
    """
    from anthropic import Anthropic

    stop_event = threading.Event()
    _sessions[job_id] = stop_event
    start_time = time.time()

    # --- Load client context (hard-fails if no Cyrene brief in Supabase) ---
    try:
        context = _load_context(company, user_id=user_id)
    except MissingCyreneBriefError as e:
        event_callback("error", {"message": str(e)})
        _sessions.pop(job_id, None)
        unregister_audio_source(job_id)
        return
    loaded = ", ".join(context.keys())
    total_chars = sum(len(v) for v in context.values())
    event_callback("status", {
        "message": f"Context loaded: {loaded} ({total_chars:,} chars).",
    })

    # --- Verify audio input is reachable ---
    # Browser path: audio_source is already registered by the caller;
    # wait_for_connection inside the capture path handles the actual
    # handshake timeout.
    # Sounddevice path: locate BlackHole device and fail fast if missing.
    device_idx: int | None = None
    if audio_source is None:
        device_idx = _find_blackhole_device()
        if device_idx is None:
            event_callback("error", {
                "message": (
                    "BlackHole audio device not found. "
                    "Install: brew install blackhole-2ch, reboot, then open Audio MIDI Setup "
                    "and create a Multi-Output Device combining BlackHole 2ch + your speakers. "
                    "Or use the cyrene.fly.dev Interview page — it captures audio in the "
                    "browser with no install needed."
                ),
            })
            _sessions.pop(job_id, None)
            return

    anthropic_client = Anthropic()

    # Open a crash-safe partial-transcript file BEFORE either capture
    # path starts. Every transcript line is appended + fsync'd in real
    # time, so an unclean shutdown (uvicorn --reload, OS kill, network
    # blip) leaves a recoverable `.partial.txt` instead of nothing.
    partial_path, partial_fh = _open_partial_transcript(company)
    event_callback("status", {
        "message": f"Recording to {partial_path.name} (auto-saved per segment).",
    })

    # --- Route to Deepgram (preferred) or Whisper (fallback) ---
    if os.environ.get("DEEPGRAM_API_KEY", "").strip():
        try:
            _run_deepgram_session(
                company=company,
                job_id=job_id,
                event_callback=event_callback,
                device_idx=device_idx,
                context=context,
                anthropic_client=anthropic_client,
                stop_event=stop_event,
                start_time=start_time,
                partial_path=partial_path,
                partial_fh=partial_fh,
                audio_source=audio_source,
            )
            unregister_audio_source(job_id)
            return
        except ImportError:
            event_callback("status", {
                "message": (
                    "deepgram-sdk not installed — falling back to local Whisper. "
                    "Install with: pip install deepgram-sdk"
                ),
            })
        except Exception as e:
            logger.exception("[Tribbie] Deepgram session failed, falling back to Whisper")
            event_callback("status", {
                "message": f"Deepgram session failed ({e}). Falling back to local Whisper.",
            })

    # --- Whisper fallback path ---
    # sounddevice is imported lazily ONLY if we're on the legacy
    # BlackHole path. On cyrene.fly.dev the Fly image has no portaudio
    # dev lib and the import would OSError — the browser WS path
    # bypasses sounddevice entirely.
    sd = None
    if audio_source is None:
        import sounddevice as _sd  # noqa: F401
        sd = _sd
    model = _get_whisper_model()
    initial_prompt = _build_initial_prompt(company)
    if initial_prompt:
        event_callback("status", {
            "message": f"Whisper primed with {len(initial_prompt)} chars of past {company} transcript context.",
        })

    # --- Audio capture state ---
    audio_q: queue.Queue[np.ndarray] = queue.Queue()
    transcribe_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
    chunk_frames = int(SAMPLE_RATE * CHUNK_SECONDS)
    silence_threshold_chunks = int(SILENCE_GAP_SECONDS / CHUNK_SECONDS)
    max_work_chunks = int(MAX_BUFFER_SECONDS / CHUNK_SECONDS)

    segment_count = 0
    transcript_lines: list[str] = []
    transcribe_error: list[str] = []
    last_suggestion_time: float = 0.0

    def _audio_cb(indata: np.ndarray, frames: int, _time_info, _status) -> None:
        audio_q.put(indata.copy())

    # --- Transcription worker (separate thread so capture never stalls) ---
    def _transcribe_worker() -> None:
        while True:
            try:
                audio_array = transcribe_q.get(timeout=1.0)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue

            if audio_array is None:  # poison pill
                break

            nonlocal segment_count
            segment_count += 1
            event_callback("status", {"message": f"Transcribing…"})

            try:
                segs, _ = model.transcribe(
                    audio_array,
                    language="en",
                    # beam_size 5 catches more hypotheses than greedy — still
                    # within latency budget on turbo.
                    beam_size=5,
                    vad_filter=True,
                    # Seed decoder with client-specific vocabulary so
                    # technical terms, acronyms, and proper nouns decode
                    # correctly without any taxonomy extraction.
                    initial_prompt=initial_prompt,
                    # Tighter silence handling to reduce Whisper's
                    # "hallucinates text during quiet stretches" failure mode.
                    no_speech_threshold=0.6,
                    log_prob_threshold=-1.0,
                    # Clamp repetition so Whisper doesn't loop on the same
                    # phrase when audio quality drops.
                    condition_on_previous_text=False,
                )
                text = " ".join(s.text for s in segs).strip()
            except Exception as te:
                logger.warning("[Tribbie] Whisper error: %s", te)
                transcribe_error.append(str(te))
                continue

            if not text:
                event_callback("status", {"message": "Listening…"})
                continue

            transcript_lines.append(text)
            _append_line(partial_fh, text)
            event_callback("text_delta", {"text": text})
            event_callback("status", {"message": "Listening…"})

            nonlocal last_suggestion_time
            now = time.time()
            if (
                len(text.split()) >= MIN_SEGMENT_WORDS
                and now - last_suggestion_time >= SUGGESTION_COOLDOWN_SECONDS
            ):
                last_suggestion_time = now
                transcript_so_far = "\n".join(transcript_lines)
                suggestion = _suggest_followup(text, context, transcript_so_far, anthropic_client)
                if suggestion:
                    event_callback("tool_result", {
                        "name": "follow_up",
                        "result": suggestion,
                        "is_error": False,
                    })

    transcribe_thread = threading.Thread(target=_transcribe_worker, daemon=True)
    transcribe_thread.start()

    work_buf: list[np.ndarray] = []
    silence_streak = 0

    def _capture_loop() -> None:
        """Shared capture-side state machine — silence detection + flush
        into the transcription queue. Consumes ``chunk`` floats from
        ``audio_q`` regardless of whether they originated from
        sounddevice (legacy) or the browser WS (production).
        """
        nonlocal silence_streak, work_buf
        while not stop_event.is_set():
            try:
                chunk = audio_q.get(timeout=0.5)
            except queue.Empty:
                continue

            rms = float(np.sqrt(np.mean(chunk ** 2)))
            work_buf.append(chunk)

            if rms < SILENCE_THRESHOLD:
                silence_streak += 1
            else:
                silence_streak = 0

            should_flush = (
                silence_streak >= silence_threshold_chunks
                or len(work_buf) >= max_work_chunks
            )
            if not should_flush:
                continue

            audio_array = np.concatenate(work_buf, axis=0).flatten()
            work_buf.clear()
            silence_streak = 0

            if len(audio_array) < SAMPLE_RATE * 0.3:
                continue  # skip sub-300ms fragments (clicks, breath)

            try:
                transcribe_q.put_nowait(audio_array)
            except queue.Full:
                logger.warning("[Tribbie] Transcription queue full — dropping segment")

    try:
        if audio_source is not None:
            # Browser-capture path: the WS handler routes ndarray chunks
            # to audio_q via set_ndarray_callback. Nothing to do here
            # except block waiting for the handshake + run the capture
            # loop until stop_event fires.
            event_callback("status", {"message": "Waiting for browser audio stream…"})
            if not audio_source.wait_for_connection(timeout=30.0):
                raise RuntimeError(
                    "Browser audio WebSocket didn't connect within 30s. "
                    "Make sure the Interview page has permission to share "
                    "your call tab audio + microphone, then retry."
                )
            audio_source.set_ndarray_callback(lambda a: audio_q.put(a))
            event_callback("status", {"message": "Recording started. Speak now…"})
            _capture_loop()
        else:
            assert sd is not None and device_idx is not None
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=chunk_frames,
                device=device_idx,
                callback=_audio_cb,
            ):
                event_callback("status", {"message": "Recording started. Speak now…"})
                _capture_loop()

    except Exception as e:
        logger.exception("[Tribbie] Fatal error in capture loop")
        event_callback("error", {"message": str(e)})
    finally:
        if audio_source is not None:
            audio_source.set_ndarray_callback(None)
        # Drain remaining audio, shut down transcription thread, clean up session
        if work_buf:
            audio_array = np.concatenate(work_buf, axis=0).flatten()
            if len(audio_array) >= SAMPLE_RATE * 0.3:
                try:
                    transcribe_q.put_nowait(audio_array)
                except queue.Full:
                    pass
        transcribe_q.put(None)  # poison pill
        transcribe_thread.join(timeout=30)
        _sessions.pop(job_id, None)

    # --- Save transcript ---
    _finalize_transcript(
        company, partial_path, partial_fh,
        transcript_lines, segment_count, start_time, event_callback,
        source="whisper",
    )
    unregister_audio_source(job_id)


def stop_session(job_id: str) -> bool:
    """Signal a running session to stop gracefully. Returns True if session was found."""
    ev = _sessions.get(job_id)
    if ev:
        ev.set()
        return True
    return False
