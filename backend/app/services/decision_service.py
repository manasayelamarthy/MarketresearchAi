"""
Decision Service - Business logic for business decision analysis.
"""
import asyncio
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_session
from app.models.decision import DecisionSession
from app.schemas.decision import DecisionCreateRequest
from app.workflows.decision_graph import run_decision_workflow, DecisionGraphState
from app.core.exceptions import NotFoundError, ValidationError
from app.core.logging import get_logger


class DecisionService:
    """Service for orchestrating multi-option decision evaluation."""

    def __init__(self):
        self.logger = get_logger("services.decision")

    async def create_decision(
        self,
        request: DecisionCreateRequest,
        session: AsyncSession,
    ) -> DecisionSession:
        """Create a new decision session."""
        decision = DecisionSession(
            question=request.question,
            context=request.context or "",
            options=[opt.model_dump() for opt in request.options],
            criteria=[crit.model_dump() for crit in request.criteria],
            status="pending",
            progress=0.0,
        )
        session.add(decision)
        await session.commit()
        await session.refresh(decision)
        self.logger.info("Decision session created", decision_id=decision.id)
        return decision

    async def get_decision(
        self,
        decision_id: UUID,
        session: AsyncSession,
    ) -> DecisionSession:
        """Get a decision session by ID."""
        result = await session.execute(
            select(DecisionSession).where(DecisionSession.id == str(decision_id))
        )
        decision = result.scalar_one_or_none()
        if not decision:
            raise NotFoundError("Decision session not found", resource="decision", resource_id=str(decision_id))
        return decision

    async def list_decisions(
        self,
        session: AsyncSession,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[List[DecisionSession], int]:
        """List decision sessions with pagination."""
        count_q = select(func.count(DecisionSession.id))
        total = (await session.execute(count_q)).scalar() or 0

        query = (
            select(DecisionSession)
            .order_by(DecisionSession.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        items = (await session.execute(query)).scalars().all()
        return list(items), total

    async def start_decision(
        self,
        decision_id: UUID,
        session: AsyncSession,
    ) -> DecisionSession:
        """Start the decision workflow in the background."""
        decision = await self.get_decision(decision_id, session)
        if decision.status not in ["pending", "failed"]:
            raise ValidationError(f"Cannot start decision with status '{decision.status}'", field="status")

        decision_id_str = str(decision.id)
        decision.status = "in_progress"
        decision.current_step = "researching_options"
        decision.progress = 0.1
        await session.commit()
        await session.refresh(decision)

        asyncio.create_task(self._run_decision_workflow(decision_id_str))
        return decision

    async def _run_decision_workflow(self, decision_id_str: str) -> None:
        """Execute decision graph and persist results."""
        async with get_session() as session:
            try:
                decision = await self.get_decision(UUID(decision_id_str), session)
                self.logger.info("Running decision workflow", decision_id=decision_id_str)

                result: DecisionGraphState = await run_decision_workflow(
                    decision_question=decision.question,
                    options=decision.options,
                    criteria=decision.criteria,
                    context=decision.context or "",
                )

                has_recommendation = bool(result.get("recommended_option") and result.get("scores"))
                decision.status = "completed" if has_recommendation else ("completed" if not result.get("errors") else "failed")
                decision.progress = 1.0
                decision.current_step = "completed"
                decision.recommended_option = result.get("recommended_option", "")
                decision.rationale = result.get("rationale", "")
                decision.confidence = result.get("confidence", 0.0)
                decision.comparisons = result.get("comparisons", [])
                decision.scores = result.get("scores", {})
                decision.risks = result.get("risks", [])
                decision.mitigations = result.get("mitigations", [])
                decision.option_research = result.get("option_research", {})

                if result.get("errors"):
                    decision.error_message = "; ".join(result["errors"])

                await session.commit()
                self.logger.info("Decision workflow completed", decision_id=decision_id_str, status=decision.status)

            except Exception as e:
                self.logger.error("Decision workflow error", decision_id=decision_id_str, error=str(e))
                decision = await self.get_decision(UUID(decision_id_str), session)
                decision.status = "failed"
                decision.error_message = str(e)
                await session.commit()

    async def cancel_decision(
        self,
        decision_id: UUID,
        session: AsyncSession,
    ) -> DecisionSession:
        """Cancel a decision session."""
        decision = await self.get_decision(decision_id, session)
        decision.status = "cancelled"
        await session.commit()
        await session.refresh(decision)
        return decision
