"""Lexical-overlap guard between Stelle's draft and the proven-format
exemplars she pulled via ``retrieve_proven_format_exemplars``.

Why this exists
---------------
The exemplars are STRUCTURAL references (cadence, hook geometry, where
the friction lives), NOT content references. Stelle is told this in
prompt, but prompt instructions don't bind under iteration pressure —
when she's stuck on a hook, the temptation to copy a specific phrase
from an exemplar is real. This module is the mechanical backstop:
flag any 6-gram (six consecutive word tokens, lowercased + alnum-
normalized) the draft shares with any exemplar.

Six was chosen empirically as the smallest gram that almost never
collides on common English while still catching paraphrase-resistant
copying. Three-grams are too noisy (lots of false positives on
common phrases like "this is the kind"); ten-grams miss minor
edits like "to be honest" → "honestly".

Output
------
A list of OverlapHit records with the offending 6-gram, the position
in the draft, and which exemplar it matched. Empty list = clean.

This is a soft signal — the caller decides what to do with it
(typically: surface to operator review, OR loop back to Stelle with a
"rewrite this sentence" instruction). Never raises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_NGRAM_SIZE = 6
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase + extract alnum tokens. Strips punctuation."""
    return _TOKEN_RE.findall((text or "").lower())


def _ngrams(tokens: list[str], n: int = _NGRAM_SIZE) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


@dataclass
class OverlapHit:
    """One n-gram collision between the draft and an exemplar."""
    ngram: tuple[str, ...]              # the 6-gram tokens
    exemplar_post_id: int | str | None  # which exemplar matched
    exemplar_creator: str | None        # creator of that exemplar
    exemplar_cluster_id: int | None     # which cluster
    draft_excerpt: str                  # ~80-char window around hit in draft

    @property
    def gram_text(self) -> str:
        return " ".join(self.ngram)


def _excerpt_around(text: str, gram: tuple[str, ...], window: int = 80) -> str:
    """Best-effort substring of the draft around where the n-gram appears.

    Tokens are normalized so we won't find an exact substring match
    against the original casing/punct text. Search for the first token
    of the gram, then expand. Falls back to gram-text + ellipses if
    we can't locate it.
    """
    if not gram:
        return ""
    needle = gram[0]
    lower = (text or "").lower()
    idx = lower.find(needle)
    if idx < 0:
        return f"…{' '.join(gram)}…"
    start = max(0, idx - window // 2)
    end = min(len(text), idx + window)
    snippet = text[start:end].replace("\n", " ").strip()
    return ("…" if start > 0 else "") + snippet + ("…" if end < len(text) else "")


def find_overlaps(
    draft: str,
    exemplars: Iterable[dict],
    n: int = _NGRAM_SIZE,
) -> list[OverlapHit]:
    """Return all n-gram collisions between ``draft`` and any exemplar.

    ``exemplars`` is the list-of-dicts returned by
    ``post_retrieval.retrieve_proven_format_exemplars``. Each dict is
    expected to have at least ``post_text``; ``post_id``,
    ``creator_username``, ``cluster_id`` are surfaced in hits when
    present.

    Order of returned hits: by position in the draft (first occurrence).
    Same n-gram appearing multiple times is only reported once
    (first hit wins).
    """
    if not draft or not exemplars:
        return []
    draft_tokens = _tokenize(draft)
    if len(draft_tokens) < n:
        return []
    draft_grams = _ngrams(draft_tokens, n)
    if not draft_grams:
        return []

    hits: list[OverlapHit] = []
    seen_grams: set[tuple[str, ...]] = set()

    for ex in exemplars:
        ex_text = (ex.get("post_text") or "") if isinstance(ex, dict) else ""
        ex_grams = _ngrams(_tokenize(ex_text), n)
        if not ex_grams:
            continue
        for g in draft_grams & ex_grams:
            if g in seen_grams:
                continue
            seen_grams.add(g)
            hits.append(
                OverlapHit(
                    ngram=g,
                    exemplar_post_id=ex.get("post_id"),
                    exemplar_creator=ex.get("creator_username"),
                    exemplar_cluster_id=ex.get("cluster_id"),
                    draft_excerpt=_excerpt_around(draft, g),
                )
            )

    # Order hits by their first appearance in the draft (best-effort —
    # same lookup as _excerpt_around). Hits whose first token doesn't
    # appear in the draft (rare; only happens with stem mismatch) sort
    # to the end.
    def _pos(h: OverlapHit) -> int:
        if not h.ngram:
            return 10**9
        idx = draft.lower().find(h.ngram[0])
        return idx if idx >= 0 else 10**9
    hits.sort(key=_pos)
    return hits


def format_overlap_report(hits: list[OverlapHit]) -> str:
    """Human-readable rendering of overlap hits. Empty string when clean."""
    if not hits:
        return ""
    lines = [
        f"⚠️ {len(hits)} {_NGRAM_SIZE}-gram overlap(s) with proven-format exemplars:",
    ]
    for i, h in enumerate(hits, 1):
        creator = h.exemplar_creator or "unknown"
        lines.append(
            f"  {i}. \"{h.gram_text}\"  (matches @{creator}, cluster "
            f"{h.exemplar_cluster_id})"
        )
        lines.append(f"     draft: {h.draft_excerpt!r}")
    lines.append(
        "These exemplars are STRUCTURAL references — borrow rhythm + "
        "geometry, NOT phrasing. Rewrite the flagged sentences in the "
        "client's voice."
    )
    return "\n".join(lines)
