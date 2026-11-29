"""Health check endpoints for API v1."""
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db_session

router = APIRouter()


@router.get("", summary="Basic health check")
async def health_check():
    """Basic health check endpoint."""
    return {"status": "healthy", "service": "market-research-ai-api"}


@router.get("/db", summary="Database health check")
async def database_health(session: AsyncSession = Depends(get_db_session)):
    """Check database connectivity."""
    try:
        result = await session.execute(text("SELECT 1"))
        result.scalar()
        return {"status": "healthy", "database": "connected"}
    except Exception as e:
        return {"status": "unhealthy", "database": "disconnected", "error": str(e)}


@router.get("/llm", summary="LLM service health check")
async def llm_health():
    """Check LLM service availability."""
    # This would test the LLM connection
    # For now, return configuration status
    from app.config import get_settings
    settings = get_settings()
    return {
        "status": "configured",
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "base_url": settings.llm_base_url,
    }