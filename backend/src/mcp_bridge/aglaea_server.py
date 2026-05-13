#!/usr/bin/env python3
"""MCP server exposing Aglaea's terminal scoring tool.

Launched as a subprocess by the Claude CLI via --mcp-config. Aglaea's
job is single-shot ("would the FOC user publish this draft as-is, and
which spans would they edit?") so unlike Irontomb / Stelle / Cyrene we
don't need retrieval tools — the voice signal is fully baked into the
system prompt before the call.

The ONE tool is ``submit_comfort_score`` (terminal). The model fills
in the args; the tool just echoes them back; the CLI wrapper extracts
the args from the stream-json ``tool_use`` event.

Why an MCP tool instead of free-form JSON output (the old
``cli_single_shot`` path):

  * Free-form JSON via assistant-text occasionally fails — model
    emits empty response, prose-then-JSON, or malformed JSON. Aglaea
    saw this in production 2026-05-02 and burned 184 Stelle cycles
    on null comfort scores.
  * Tool calls are schema-validated — the model is forced into a
    valid call to satisfy the agent contract. Same pattern Irontomb
    has used reliably for months.

This server has no env-var dependencies; the comfort-check has no
client/company state outside the prompt.
"""

from __future__ import annotations

import json
import os
import sys

# Ensure project root is on sys.path so imports work when launched as
# a standalone subprocess.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from backend.src.mcp_bridge.server import MCPServer

server = MCPServer("aglaea-tools")


# ---------------------------------------------------------------------------
# Tool: submit_comfort_score (terminal)
# ---------------------------------------------------------------------------
server.register(
    name="submit_comfort_score",
    description=(
        "Submit your comfort assessment. Ends the session.\n"
        "  score   — integer 0-10. 10 = the FOC would publish as-is "
        "with no edits. 0 = they would refuse to publish at all. 7 "
        "is a typical 'on-voice but they'd tweak a phrase' baseline.\n"
        "  summary — one sentence (≤200 chars) explaining the score: "
        "what works, what they'd edit, why.\n"
        "  flagged_spans — list of {quote, reason} for specific spans "
        "in the draft the FOC would change. Empty list if the draft "
        "is clean."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "score": {
                "type": "integer",
                "minimum": 0,
                "maximum": 10,
                "description": (
                    "0-10 comfort score. Integer. Required."
                ),
            },
            "summary": {
                "type": "string",
                "description": (
                    "One-sentence summary (≤200 chars) of the FOC's "
                    "comfort. Required even when the score is 10 — "
                    "explain WHY they'd ship it as-is."
                ),
            },
            "flagged_spans": {
                "type": "array",
                "description": (
                    "Specific spans the FOC would edit before "
                    "publishing. Empty list when the draft is clean. "
                    "Each entry is {quote: <verbatim phrase from "
                    "draft>, reason: <why the FOC would change it, "
                    "anchored in their published voice>}."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "quote": {
                            "type": "string",
                            "description": (
                                "Verbatim phrase from the draft that "
                                "the FOC would edit. Should be a "
                                "specific span, not the whole post."
                            ),
                        },
                        "reason": {
                            "type": "string",
                            "description": (
                                "Why the FOC would edit this span — "
                                "anchor in their published voice "
                                "(e.g. 'reads academic, his published "
                                "posts use punchy declaratives')."
                            ),
                        },
                    },
                    "required": ["quote", "reason"],
                },
            },
        },
        "required": ["score", "summary", "flagged_spans"],
    },
    # Echo args back — the CLI wrapper extracts the input from the
    # stream-json tool_use event regardless of what we return here,
    # but echoing keeps the tool semantics clean.
    handler=lambda args: json.dumps({"submitted": True, **(args or {})}),
)


if __name__ == "__main__":
    server.run()
