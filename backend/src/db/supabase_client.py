"""Named Supabase client accessors.

Two Supabase projects matter to Amphoreus:

  * **Jacquard** — read via ``get_jacquard_supabase()``. Source of truth
    for external Jacquard-owned state. Use ONLY when we genuinely need
    fresh, un-mirrored data (e.g. a user that was created in Jacquard
    since the last 8-hour sync). Almost nothing should need this after
    the agent-read migration.

  * **Amphoreus mirror** — read via ``get_amphoreus_supabase()``. A
    one-way mirror of the Jacquard tables we care about, plus
    Amphoreus-native tables (cyrene_briefs, local_posts, etc.). This
    is the default choice for every agent, router, and service.

The legacy ``get_supabase()`` function is kept as a deprecated alias
pointing at Jacquard — existing call sites still work until they're
migrated one-by-one. See ``MIGRATION_RUNBOOK.md``.
"""

from __future__ import annotations

import os
import warnings
from functools import lru_cache

from supabase import Client, create_client

from backend.src.core.config import get_settings


# ---------------------------------------------------------------------------
# Canonical, unambiguous accessors. Prefer these going forward.
# ---------------------------------------------------------------------------

@lru_cache
def get_jacquard_supabase() -> Client:
    """Connect to Jacquard's Supabase project.

    Credentials from env ``SUPABASE_URL`` + ``SUPABASE_KEY`` via
    pydantic settings. Only use this when a caller truly needs fresh
    unmirrored data — every agent read path should prefer
    :func:`get_amphoreus_supabase` via the mirror.
    """
    settings = get_settings()
    if not settings.supabase_url or not settings.supabase_key:
        raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set in .env")
    return create_client(settings.supabase_url, settings.supabase_key)


@lru_cache
def get_amphoreus_supabase() -> Client:
    """Connect to the Amphoreus-owned Supabase project.

    Credentials from env ``AMPHOREUS_SUPABASE_URL`` +
    ``AMPHOREUS_SUPABASE_KEY``. This is the default source for every
    agent/router/service — holds the mirror of Jacquard's schema plus
    Amphoreus-native tables (``local_posts``, ``cyrene_briefs``,
    ``sync_runs``, etc.).
    """
    url = os.environ.get("AMPHOREUS_SUPABASE_URL", "").strip()
    key = os.environ.get("AMPHOREUS_SUPABASE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError(
            "AMPHOREUS_SUPABASE_URL and AMPHOREUS_SUPABASE_KEY must be set in .env"
        )
    return create_client(url.rstrip("/"), key)


# ---------------------------------------------------------------------------
# Deprecated — kept to unblock the incremental migration only.
# ---------------------------------------------------------------------------

def get_supabase() -> Client:
    """DEPRECATED. Currently aliases :func:`get_jacquard_supabase`.

    Every existing call site should be audited and switched to either
    :func:`get_amphoreus_supabase` (preferred) or
    :func:`get_jacquard_supabase` (only when unmirrored data is
    needed). See ``MIGRATION_RUNBOOK.md`` for the sweep.

    We keep the function live (rather than raising ``DeprecationWarning``
    noisily) so the code continues to run mid-migration. Remove once
    every caller has been migrated.
    """
    return get_jacquard_supabase()
