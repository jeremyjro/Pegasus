"""Supabase Auth JWT verification — the replacement for ``cf_access.py``.

Supabase issues a short-lived access token (JWT) on successful Google
sign-in. The frontend stores it in a cookie (``sb-<project-ref>-auth-token``
by default) and attaches it as ``Authorization: Bearer <token>`` on
backend calls.

We validate the token by calling Supabase's ``/auth/v1/user`` endpoint
with the token. If it's valid, Supabase returns the user object. We
cache the validation result for ``CACHE_TTL_SECONDS`` so we don't hit
Supabase on every request.

Why not local JWT verification:
  * Supabase rotates signing keys periodically; remote validation is
    always in sync
  * For 6 internal users hitting the app at low QPS, the cache hit
    rate is ~100% and the miss cost is ~30ms over the public internet

Env:
  ``AMPHOREUS_SUPABASE_URL``  — project URL
  ``AMPHOREUS_SUPABASE_KEY``  — service-role key (used as ``apikey``
                                header on validation calls)

Verifier is disabled when either env var is blank → every request
becomes ``ANONYMOUS_DEV_USER``. Matches cf_access.py's local-dev
behaviour so the two modes are interchangeable.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

logger = logging.getLogger("amphoreus.auth")

CACHE_TTL_SECONDS = 300  # 5 min — token lifetime is typically 60 min, safe to cache fraction of that
VALIDATION_TIMEOUT = 5.0


@dataclass(frozen=True)
class AuthedUser:
    """Authenticated Supabase identity — shape-compatible with
    cf_access.AuthedUser so downstream middleware / ACL code works
    unchanged."""

    email: str
    sub: str  # Supabase user id

    @property
    def is_anonymous(self) -> bool:
        return not self.email


ANONYMOUS_DEV_USER = AuthedUser(email="dev@localhost", sub="local-dev")


class SupabaseAuthVerifier:
    """Validate a user's Supabase access token.

    Disabled (returns ``ANONYMOUS_DEV_USER`` from every call) when the
    env vars aren't set — matches cf_access.py semantics so local-dev
    bypass behaves identically across the two modes.
    """

    def __init__(self, url: str, service_key: str):
        self._url = url.rstrip("/") if url else ""
        self._service_key = service_key
        self._cache: dict[str, tuple[AuthedUser, float]] = {}
        self._cache_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self._url and self._service_key)

    def verify(self, token: str) -> AuthedUser:
        """Validate ``token`` → AuthedUser. Raises ``ValueError`` on
        invalid token so callers can translate to 401.
        """
        if not token:
            raise ValueError("empty token")
        key = hashlib.sha256(token.encode("utf-8")).hexdigest()

        now = time.time()
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit and hit[1] > now:
                return hit[0]

        # Miss → validate remotely
        user = self._validate_remote(token)
        with self._cache_lock:
            self._cache[key] = (user, now + CACHE_TTL_SECONDS)
            # Trim cache if it grows large (we never cleanup expired entries
            # in the hot path; do it opportunistically here)
            if len(self._cache) > 500:
                # Drop any entry whose expiry is in the past
                stale = [k for k, (_, exp) in self._cache.items() if exp <= now]
                for k in stale:
                    self._cache.pop(k, None)
        return user

    def _validate_remote(self, token: str) -> AuthedUser:
        if not self.enabled:
            raise ValueError("verifier disabled (URL/key missing)")
        req = urllib.request.Request(
            f"{self._url}/auth/v1/user",
            headers={
                "Authorization": f"Bearer {token}",
                "apikey": self._service_key,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=VALIDATION_TIMEOUT) as r:
                body = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            # 401 / 403 → invalid token. Other codes → transient, re-raise as ValueError
            # so the middleware returns 401 rather than 500.
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            raise ValueError(f"supabase auth rejected token ({e.code}): {detail}") from e
        except Exception as e:
            raise ValueError(f"supabase auth call failed: {e}") from e

        email = (body.get("email") or "").strip().lower()
        sub = body.get("id") or body.get("sub") or ""
        if not email or not sub:
            raise ValueError("supabase returned no email/sub")
        return AuthedUser(email=email, sub=sub)

    def clear_cache(self) -> None:
        """Drop all cached validations (tests / after mass sign-out)."""
        with self._cache_lock:
            self._cache.clear()


def build_verifier_from_env() -> SupabaseAuthVerifier:
    """Factory used by ``main.py``. Pulls env vars at call time so tests
    can monkey-patch before instantiation."""
    return SupabaseAuthVerifier(
        url=os.environ.get("AMPHOREUS_SUPABASE_URL", ""),
        service_key=os.environ.get("AMPHOREUS_SUPABASE_KEY", ""),
    )
