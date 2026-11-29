"""
Research API endpoints.
"""
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db_session
from app.schemas.research import (
    ResearchCreateRequest,
    ResearchUpdateRequest,
    ResearchQueryParams,
    ResearchSessionResponse,
    ResearchListResponse,
    ResearchStatus,
    ResearchType,
)
from app.services.research_service import ResearchService
from app.core.exceptions import NotFoundError, ValidationError


router = APIRouter()
research_service = ResearchService()


@router.post(
    "",
    response_model=ResearchSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new research session",
)
async def create_research(
    request: ResearchCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Create a new research session.

    This initiates an asynchronous research process. The session will start
    with status 'pending' and transition to 'in_progress' when processing begins.
    """
    import logging
    logger = logging.getLogger(__name__)
    logger.info("create_research called", extra={"question": request.question})
    try:
        research = await research_service.create_research(request, session)
        logger.info("create_research success", extra={"research_id": str(research.id)})
        return ResearchSessionResponse.model_validate(research)
    except Exception as e:
        logger.error("create_research error", extra={"error": str(e)}, exc_info=True)
        raise


@router.get(
    "",
    response_model=ResearchListResponse,
    summary="List research sessions",
)
async def list_research(
    params: ResearchQueryParams = Depends(),
    session: AsyncSession = Depends(get_db_session),
):
    """
    List research sessions with pagination and filtering.
    """
    items, total = await research_service.list_research(
        session=session,
        status=params.status,
        research_type=params.research_type,
        page=params.page,
        page_size=params.page_size,
    )

    research_items = [ResearchSessionResponse.model_validate(item) for item in items]

    return ResearchListResponse(
        items=research_items,
        total=total,
        page=params.page,
        page_size=params.page_size,
        total_pages=(total + params.page_size - 1) // params.page_size,
    )


@router.get(
    "/{research_id}",
    response_model=ResearchSessionResponse,
    summary="Get a research session by ID",
)
async def get_research(
    research_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Get a specific research session by ID.
    """
    research = await research_service.get_research(research_id, session)
    return ResearchSessionResponse.model_validate(research)


@router.patch(
    "/{research_id}",
    response_model=ResearchSessionResponse,
    summary="Update a research session",
)
async def update_research(
    research_id: UUID,
    request: ResearchUpdateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Update a research session.
    """
    research = await research_service.update_research(research_id, request, session)
    return ResearchSessionResponse.model_validate(research)


@router.delete(
    "/{research_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a research session",
)
async def delete_research(
    research_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Delete a research session.
    """
    await research_service.delete_research(research_id, session)


@router.post(
    "/{research_id}/start",
    response_model=ResearchSessionResponse,
    summary="Start research processing",
)
async def start_research(
    research_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Start processing a pending research session.
    This triggers the multi-agent research workflow.
    """
    research = await research_service.start_research(research_id, session)
    return ResearchSessionResponse.model_validate(research)


@router.post(
    "/{research_id}/cancel",
    response_model=ResearchSessionResponse,
    summary="Cancel a research session",
)
async def cancel_research(
    research_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Cancel an in-progress research session.
    """
    research = await research_service.cancel_research(research_id, session)
    return ResearchSessionResponse.model_validate(research)


@router.get(
    "/{research_id}/sources",
    summary="Get sources for a research session",
)
async def get_research_sources(
    research_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """
    Get all sources used in a research session.
    """
    sources = await research_service.get_sources(research_id, session)
    return [{"id": s.id, "title": s.title, "url": s.url, "source_type": s.source_type, "credibility_score": s.credibility_score} for s in sources]


@router.get(
    "/{research_id}/export",
    summary="Export research report as HTML, Markdown, or JSON",
)
async def export_research_report(
    research_id: UUID,
    format: str = Query("html", pattern="^(html|markdown|json)$"),
    session: AsyncSession = Depends(get_db_session),
):
    """
    Export formatted report with citations and executive styling.
    """
    from fastapi import Response
    content, content_type = await research_service.export_report(research_id, format, session)
    return Response(content=content, media_type=content_type)


@router.get(
    "/{research_id}/stream",
    summary="Stream research progress via Server-Sent Events (SSE)",
)
async def stream_research_progress(
    research_id: UUID,
):
    """
    Stream real-time status and agent workflow transitions via SSE.
    """
    import asyncio
    import json
    from fastapi.responses import StreamingResponse
    from app.database import get_session

    async def event_generator():
        last_step = None
        last_status = None
        for _ in range(120):  # Stream for up to 120 seconds
            async with get_session() as session:
                try:
                    research = await research_service.get_research(research_id, session)
                    data = {
                        "id": str(research.id),
                        "status": research.status,
                        "progress": research.progress,
                        "current_step": research.current_step,
                        "error_message": research.error_message,
                        "has_report": bool(research.report),
                    }
                    if research.current_step != last_step or research.status != last_status:
                        last_step = research.current_step
                        last_status = research.status
                        yield f"data: {json.dumps(data)}\n\n"

                    if research.status in ["completed", "failed", "cancelled"]:
                        break
                except Exception as e:
                    yield f"data: {json.dumps({'error': str(e)})}\n\n"
                    break
            await asyncio.sleep(1.0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
