"""Auth API — permissions, profile."""

import logging

from fastapi import APIRouter

from backend.src.api.middleware.auth import CurrentUser

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.get("/permissions")
async def get_permissions(user: CurrentUser):
    """Return current user's permissions and role."""
    return {
        "user_id": user.user_id,
        "email": user.email,
        "role": user.role,
        "company_id": user.company_id,
    }


@router.get("/profile")
async def get_profile(user: CurrentUser):
    """Return current user's profile from the Amphoreus mirror.

    Note: ``role`` is pulled from the ``CurrentUser`` dependency (set at
    auth middleware time, not persisted on ``users`` — the column doesn't
    exist in Jacquard's or the mirror's schema). Dropping it from the
    SELECT so the query doesn't 400.
    """
    try:
        from backend.src.db.supabase_client import get_amphoreus_supabase
        sb = get_amphoreus_supabase()
        result = (
            sb.table("users")
            .select("id, first_name, last_name, email, company_id, linkedin_url")
            .eq("id", user.user_id)
            .limit(1)
            .execute()
        )
        if result.data:
            # Surface ``role`` from the auth context so the shape is unchanged.
            return {"profile": {**result.data[0], "role": user.role}}
        return {"profile": {"user_id": user.user_id, "email": user.email, "role": user.role}}
    except Exception as e:
        logger.warning("Failed to fetch profile: %s", e)
        return {"profile": {"user_id": user.user_id, "email": user.email, "role": user.role}}
