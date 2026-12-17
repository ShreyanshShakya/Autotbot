"""Health check endpoint."""

from fastapi import APIRouter, status

from app.core.config import get_settings

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    summary="Health check",
    description="Check if the service is running",
    response_description="Service status",
)
async def health_check() -> dict[str, str]:
    """Health check endpoint.

    Returns:
        Service status information.
    """
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name.lower(),
    }
