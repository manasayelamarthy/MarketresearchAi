"""
Decision API endpoints - Multi-option evaluation & business decision support.
"""
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db_session
from app.schemas.decision import (
    DecisionCreateRequest,
    DecisionResponse,
    DecisionListResponse,
)
from app.services.decision_service import DecisionService

router = APIRouter()
decision_service = DecisionService()


@router.post(
    "",
    response_model=DecisionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new decision evaluation session",
)
async def create_decision(
    request: DecisionCreateRequest,
    session: AsyncSession = Depends(get_db_session),
):
    """Create a new decision session with options and criteria."""
    decision = await decision_service.create_decision(request, session)
    return DecisionResponse.model_validate(decision)


@router.get(
    "",
    response_model=DecisionListResponse,
    summary="List decision sessions",
)
async def list_decisions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
):
    """List decision sessions with pagination."""
    items, total = await decision_service.list_decisions(session, page, page_size)
    return DecisionListResponse(
        items=[DecisionResponse.model_validate(it) for it in items],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=(total + page_size - 1) // page_size if total > 0 else 1,
    )


@router.get(
    "/{decision_id}",
    response_model=DecisionResponse,
    summary="Get a decision session by ID",
)
async def get_decision(
    decision_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """Get full details and recommendation for a decision session."""
    decision = await decision_service.get_decision(decision_id, session)
    return DecisionResponse.model_validate(decision)


@router.post(
    "/{decision_id}/start",
    response_model=DecisionResponse,
    summary="Start processing a decision evaluation",
)
async def start_decision(
    decision_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """Trigger the multi-agent decision analysis workflow."""
    decision = await decision_service.start_decision(decision_id, session)
    return DecisionResponse.model_validate(decision)


@router.post(
    "/{decision_id}/cancel",
    response_model=DecisionResponse,
    summary="Cancel a decision session",
)
async def cancel_decision(
    decision_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """Cancel an active decision evaluation."""
    decision = await decision_service.cancel_decision(decision_id, session)
    return DecisionResponse.model_validate(decision)
