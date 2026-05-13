"""Deploy admin router — /api/deploy.

Localhost-only endpoint for pushing code to Fly. Gated on auth being
disabled (local dev mode) so it can never be triggered from production.

Previously also exposed ``/data`` for rsync'ing ``memory/{company}/``
to the Fly volume, but the data layer has since moved off disk onto
the Amphoreus Supabase — there's nothing left to push.
"""

import logging
import subprocess
import threading
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/deploy", tags=["deploy"])

_PROJECT_ROOT = Path(__file__).resolve().parents[4]

# Track running deployments so we don't overlap
_active_lock = threading.Lock()
_active: dict[str, dict] = {}  # key → {"status": ..., "log": ...}


def _require_local(request: Request) -> None:
    """Only allow deploy actions from local dev (no public auth in front).

    We refuse when either the CF Access verifier or the Supabase verifier
    is enabled — that's the signal that the server is sitting behind a
    real auth gate, i.e. "this is prod." Local dev (both verifiers
    disabled, ANONYMOUS_DEV_USER applied) gets through.
    """
    cf_verifier = getattr(request.app.state, "cf_verifier", None)
    supabase_verifier = getattr(request.app.state, "supabase_verifier", None)
    if (cf_verifier and cf_verifier.enabled) or (
        supabase_verifier and supabase_verifier.enabled
    ):
        raise HTTPException(
            status_code=403,
            detail="Deploy endpoints are disabled in production.",
        )


class DeployRequest(BaseModel):
    target: str = "both"  # "backend", "frontend", "both"


@router.post("/code")
async def deploy_code(req: DeployRequest, request: Request):
    """Deploy code to Fly (backend, frontend, or both)."""
    _require_local(request)

    if req.target not in ("backend", "frontend", "both"):
        raise HTTPException(status_code=400, detail="target must be backend, frontend, or both")

    key = f"code-{req.target}"
    with _active_lock:
        if key in _active and _active[key]["status"] == "running":
            return {"status": "already_running", "message": "A deploy is already in progress."}
        _active[key] = {"status": "running", "log": ""}

    def _run():
        script = _PROJECT_ROOT / "deploy.sh"
        try:
            result = subprocess.run(
                [str(script), req.target],
                cwd=str(_PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=600,
            )
            with _active_lock:
                _active[key] = {
                    "status": "completed" if result.returncode == 0 else "failed",
                    "log": (result.stdout or "") + (result.stderr or ""),
                    "returncode": result.returncode,
                }
            if result.returncode == 0:
                logger.info("[deploy] code deploy (%s) succeeded", req.target)
            else:
                logger.warning("[deploy] code deploy (%s) failed: %s", req.target, result.stderr[:300])
        except subprocess.TimeoutExpired:
            with _active_lock:
                _active[key] = {"status": "failed", "log": "Timed out after 600s"}
            logger.warning("[deploy] code deploy (%s) timed out", req.target)
        except Exception as e:
            with _active_lock:
                _active[key] = {"status": "failed", "log": str(e)}
            logger.exception("[deploy] code deploy (%s) error", req.target)

    threading.Thread(target=_run, daemon=True, name=f"deploy-{key}").start()
    return {"status": "started", "target": req.target, "key": key}


@router.get("/status/{key}")
async def deploy_status(key: str, request: Request):
    """Poll the status of a deploy/push operation."""
    _require_local(request)

    with _active_lock:
        job = _active.get(key)
    if not job:
        raise HTTPException(status_code=404, detail="No deploy job with that key")
    return {"key": key, **job}
