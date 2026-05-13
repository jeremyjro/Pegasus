"""Generate text descriptions of context-file images at upload time.

**Why this exists:** context files (logos, product screenshots, brand
decks, pasted-into-textarea screenshots) were previously invisible to
agents — ``extracted_text`` came out NULL for any image content type,
so Stelle / Cyrene / Tribbie had no way to "see" them. Rather than
wire image bytes through every agent's Claude call at inference time
(expensive, per-request cost, CLI-path friction), we run one Claude
multimodal pass at upload and store the textual description in
``extracted_text``. Agents keep reading strings; the information is
preserved lossy-but-useful.

**Cost:** one Sonnet 4.6 multimodal call per image. At ~1500 tokens
(image) + ~500 tokens out → roughly $0.012 per image at current
Sonnet pricing ($3/MTok in, $15/MTok out). Still cheap enough to run
unconditionally on every image upload, but ~12× more expensive than
Haiku.

**Model choice:** Sonnet over Haiku because image descriptions are
the *only* representation agents ever see of the image. Haiku's
descriptions are workable but miss subtleties that matter downstream
— specific brand wordmarks inside a logo, fine-grained chart labels,
UI text in product screenshots, nuanced colour palettes. Sonnet
catches those details reliably. Since the description is cached in
``extracted_text`` forever and read by every agent across every
inference, paying 12× at upload time to buy permanent higher
fidelity is the right tradeoff. Upgrade to Opus if/when someone
produces a specific case Sonnet gets wrong; until then Sonnet is
the sweet spot.

**Failure policy:** returns ``None`` on any failure. Upload path
stores that as ``extracted_text=NULL`` and keeps the blob — matches
the pre-describer behaviour, so a describer outage never blocks
uploads.

**Model routing:** goes through the Anthropic SDK directly, NOT the
Claude CLI shim. The CLI shim is optimized for streaming, tool-use,
and agent loops; single-shot multimodal description is a cleaner fit
for the SDK. The CLI leak-guard is aware of this — we use the SDK
path deliberately, not accidentally, so the guard won't log a
warning (see ``cli_leak_guard.py`` for the allow-list mechanism).
"""

from __future__ import annotations

import base64
import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Anthropic multimodal accepts: image/jpeg, image/png, image/gif, image/webp.
# HEIC/HEIF aren't supported natively — upload path should convert upstream
# if we start seeing them (iOS default; rare in our pipeline so far).
_SUPPORTED_IMAGE_TYPES = frozenset({
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/gif",
    "image/webp",
})

# Hard cap to keep single descriptions from bloating prompt budgets
# downstream when every agent concatenates extracted_text into its
# system prompt. ~600 tokens ≈ 2400 chars, enough for a thorough
# description of a logo, slide, or product screenshot.
_MAX_DESCRIPTION_CHARS = 2400


_DESCRIBER_PROMPT = """You are describing an uploaded image so that downstream AI agents \
(writing LinkedIn posts and running content strategy) can reason about it \
without seeing it directly. Produce a single dense paragraph covering:

- What the image IS (logo / product screenshot / chart / photo / slide / etc.)
- Any text visible in the image (transcribe it verbatim when short, summarize when long)
- Dominant colors + visual style (corporate / playful / minimalist / etc.)
- Brand / product indicators (logos, company names, product UI elements)
- Subject matter if it's a photograph (people, setting, objects, mood)
- Data / numbers if it's a chart (title, axes, key values, trend direction)

Write for a reader who cannot see the image. Be specific and concrete. \
Avoid filler phrases like "the image shows" — just describe what's there. \
Under 400 words."""


def is_image_content_type(content_type: Optional[str]) -> bool:
    """Quick filter used by callers to decide whether to invoke the
    describer. Case-insensitive; tolerates missing parameters like
    ``image/png; charset=binary``."""
    if not content_type:
        return False
    base = content_type.split(";", 1)[0].strip().lower()
    return base in _SUPPORTED_IMAGE_TYPES


def describe_image(
    body: bytes,
    content_type: str,
    *,
    filename: Optional[str] = None,
) -> Optional[str]:
    """Return a text description of the image bytes, or None on any
    failure / unsupported type.

    ``filename`` is logged for traceability only — it isn't fed into
    the prompt because filenames are often meaningless (``IMG_0472.png``)
    and when they ARE meaningful (``highwire-sales-deck-page3.png``)
    we don't want the model biasing toward the name instead of the
    actual pixels.
    """
    if not body:
        return None
    base_type = (content_type or "").split(";", 1)[0].strip().lower()
    if base_type not in _SUPPORTED_IMAGE_TYPES:
        logger.debug(
            "[image_describer] skipping unsupported content_type=%s filename=%s",
            content_type, filename,
        )
        return None

    # Normalise ``image/jpg`` → ``image/jpeg`` — Anthropic's API only
    # accepts the latter form. Browsers / curl commands sometimes
    # stamp the non-standard variant.
    media_type = "image/jpeg" if base_type == "image/jpg" else base_type

    try:
        from anthropic import Anthropic
    except Exception as exc:
        logger.warning("[image_describer] anthropic SDK unavailable: %s", exc)
        return None

    # The describer always goes through the SDK, not the CLI shim. It's
    # a single-shot multimodal call with no tool use, no streaming, no
    # agent loop — SDK is the right fit and keeps the CLI path free
    # for the interactive agents that actually benefit from it.
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        logger.warning(
            "[image_describer] ANTHROPIC_API_KEY not set — skipping "
            "description for %s (%s). Set the key to enable image "
            "ingestion, or live with extracted_text=NULL for images.",
            filename, content_type,
        )
        return None

    try:
        client = Anthropic(api_key=api_key)
        b64 = base64.standard_b64encode(body).decode("ascii")
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=800,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": _DESCRIBER_PROMPT},
                    ],
                }
            ],
        )
    except Exception as exc:
        logger.warning(
            "[image_describer] Anthropic call failed for %s (%s): %s",
            filename, content_type, exc,
        )
        return None

    # Extract text from the response. Claude returns a list of content
    # blocks; we want the concatenated text from the ``text`` type ones.
    try:
        parts = []
        for block in resp.content or []:
            if getattr(block, "type", "") == "text":
                parts.append(getattr(block, "text", "") or "")
        description = " ".join(p.strip() for p in parts if p.strip()).strip()
    except Exception as exc:
        logger.warning("[image_describer] response parse failed: %s", exc)
        return None

    if not description:
        return None
    if len(description) > _MAX_DESCRIPTION_CHARS:
        description = description[:_MAX_DESCRIPTION_CHARS].rstrip() + "…"

    logger.info(
        "[image_describer] described %s (%s, %d bytes) → %d chars",
        filename, content_type, len(body), len(description),
    )
    return description
