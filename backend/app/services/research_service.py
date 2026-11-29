"""
Research Service - Business logic for research operations.
"""
from typing import Any, Dict, List, Optional
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_session
from app.models.research import ResearchSession, ResearchSource
from app.schemas.research import (
    ResearchCreateRequest,
    ResearchUpdateRequest,
    ResearchStatus,
    ResearchType,
)
from app.workflows.research_graph import run_research_workflow, ResearchGraphState
from app.core.exceptions import NotFoundError, ValidationError
from app.core.logging import get_logger


class ResearchService:
    """Service for managing research sessions and executing workflows."""

    def __init__(self):
        self.logger = get_logger("services.research")

    async def create_research(
        self,
        request: ResearchCreateRequest,
        session: AsyncSession,
    ) -> ResearchSession:
        """Create a new research session."""
        research = ResearchSession(
            question=request.question,
            research_type=request.research_type.value,
            context=request.context,
            max_sources=request.max_sources,
            max_iterations=request.max_iterations,
            temperature=request.temperature,
            status=ResearchStatus.PENDING.value,
        )

        session.add(research)
        await session.commit()
        await session.refresh(research)

        self.logger.info("Research session created", research_id=str(research.id))
        return research

    async def get_research(
        self,
        research_id: UUID,
        session: AsyncSession,
    ) -> ResearchSession:
        """Get a research session by ID."""
        result = await session.execute(
            select(ResearchSession).where(ResearchSession.id == str(research_id))
        )
        research = result.scalar_one_or_none()

        if not research:
            raise NotFoundError("Research session not found", resource="research", resource_id=str(research_id))

        return research

    async def list_research(
        self,
        session: AsyncSession,
        status: Optional[ResearchStatus] = None,
        research_type: Optional[ResearchType] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[List[ResearchSession], int]:
        """List research sessions with pagination."""
        query = select(ResearchSession)
        count_query = select(func.count(ResearchSession.id))

        if status:
            query = query.where(ResearchSession.status == status.value)
            count_query = count_query.where(ResearchSession.status == status.value)

        if research_type:
            query = query.where(ResearchSession.research_type == research_type.value)
            count_query = count_query.where(ResearchSession.research_type == research_type.value)

        total_result = await session.execute(count_query)
        total = total_result.scalar() or 0

        query = query.order_by(ResearchSession.created_at.desc())
        query = query.offset((page - 1) * page_size).limit(page_size)

        result = await session.execute(query)
        items = result.scalars().all()

        return list(items), total

    async def update_research(
        self,
        research_id: UUID,
        request: ResearchUpdateRequest,
        session: AsyncSession,
    ) -> ResearchSession:
        """Update a research session."""
        research = await self.get_research(research_id, session)

        update_data = request.model_dump(exclude_unset=True)
        for field, value in update_data.items():
            if hasattr(research, field):
                setattr(research, field, value)

        await session.commit()
        await session.refresh(research)

        return research

    async def delete_research(
        self,
        research_id: UUID,
        session: AsyncSession,
    ) -> None:
        """Delete a research session."""
        research = await self.get_research(research_id, session)
        await session.delete(research)
        await session.commit()

    async def start_research(
        self,
        research_id: UUID,
        session: AsyncSession,
    ) -> ResearchSession:
        """Start research processing asynchronously."""
        research = await self.get_research(research_id, session)

        if research.status != ResearchStatus.PENDING.value:
            raise ValidationError(
                f"Cannot start research with status '{research.status}'",
                field="status",
            )

        research_id_str = str(research.id)

        # Update status
        research.status = ResearchStatus.IN_PROGRESS.value
        research.current_step = "initializing"
        research.progress = 0.0
        await session.commit()
        await session.refresh(research)

        # Run workflow in background using ID string
        import asyncio
        asyncio.create_task(self._run_research_workflow(research_id_str))

        return research

    async def _run_research_workflow(self, research_id_str: str) -> None:
        """Run the research workflow and update database."""
        async with get_session() as session:
            try:
                # Refresh research object in new session
                research = await self.get_research(UUID(research_id_str), session)

                self.logger.info("Starting research workflow", research_id=research_id_str)

                # Execute workflow
                result: ResearchGraphState = await run_research_workflow(
                    question=research.question,
                    context=research.context or "",
                    research_type=research.research_type,
                    max_sources=research.max_sources,
                    max_iterations=research.max_iterations,
                    temperature=research.temperature or 0.1,
                )

                # Update research with results
                research.status = ResearchStatus.COMPLETED.value if not result["errors"] else ResearchStatus.FAILED.value
                research.progress = 1.0
                research.current_step = "completed"
                research.report = {
                    "executive_summary": result["executive_summary"],
                    "final_report": result["final_report"],
                    "findings": result["findings"],
                    "insights": result["insights"],
                    "recommendations": result["recommendations"],
                    "strategy": result["strategy"],
                    "critiques": result["critiques"],
                    "validation_score": result["validation_score"],
                }
                research.findings = result["findings"]
                research.sources_used = [s.get("title", "") for s in result["sources"]]
                research.tokens_used = 0  # TODO: Track from LLM responses
                research.cost_estimate = 0.0

                # Save sources
                for source_data in result["sources"]:
                    source = ResearchSource(
                        research_id=research_id_str,
                        title=source_data.get("title", ""),
                        url=source_data.get("url", ""),
                        source_type=source_data.get("source_type", "web"),
                        credibility_score=source_data.get("credibility_score"),
                        snippet=source_data.get("snippet", ""),
                        metadata_=source_data,
                    )
                    session.add(source)

                if result["errors"]:
                    research.error_message = "; ".join(result["errors"])

                await session.commit()

                self.logger.info(
                    "Research workflow completed",
                    research_id=research_id_str,
                    status=research.status,
                    validation_score=result["validation_score"],
                )

            except Exception as e:
                self.logger.error("Research workflow failed", research_id=research_id_str, error=str(e))
                try:
                    failed_res = await self.get_research(UUID(research_id_str), session)
                    failed_res.status = ResearchStatus.FAILED.value
                    failed_res.error_message = str(e)
                    await session.commit()
                except Exception as inner_e:
                    self.logger.error("Failed to mark research as failed", error=str(inner_e))

    async def cancel_research(
        self,
        research_id: UUID,
        session: AsyncSession,
    ) -> ResearchSession:
        """Cancel a research session."""
        research = await self.get_research(research_id, session)

        if research.status not in [ResearchStatus.PENDING.value, ResearchStatus.IN_PROGRESS.value]:
            raise ValidationError(
                f"Cannot cancel research with status '{research.status}'",
                field="status",
            )

        research.status = ResearchStatus.CANCELLED.value
        await session.commit()
        await session.refresh(research)

        return research

    async def get_sources(
        self,
        research_id: UUID,
        session: AsyncSession,
    ) -> List[ResearchSource]:
        """Get sources for a research session."""
        result = await session.execute(
            select(ResearchSource).where(ResearchSource.research_id == str(research_id))
        )
        return list(result.scalars().all())

    async def export_report(
        self,
        research_id: UUID,
        export_format: str,
        session: AsyncSession,
    ) -> tuple[str, str]:
        """Export research report as markdown or styled HTML. Returns (content, content_type)."""
        research = await self.get_research(research_id, session)
        sources = await self.get_sources(research_id, session)

        report_data = research.report or {}
        exec_summary = report_data.get("executive_summary") or "Executive summary pending."
        final_report = report_data.get("final_report") or f"# Research on {research.question}\n\nAnalysis in progress."
        score = report_data.get("validation_score", 0.0)

        if export_format.lower() == "markdown":
            sources_md = "\n".join([f"- [{s.title}]({s.url}) (Credibility: {s.credibility_score or 'N/A'})" for s in sources])
            content = f"""# Market Research & Business Decision Report
**Question:** {research.question}
**Type:** {research.research_type}
**Status:** {research.status}
**Validation Score:** {score:.0%}

---

## Executive Summary
{exec_summary}

---

{final_report}

---

## Verified Citations & Evidence
{sources_md}
"""
            return content, "text/markdown"

        elif export_format.lower() == "html":
            sources_html = "".join([
                f'<li><a href="{s.url}" target="_blank"><strong>{s.title}</strong></a> '
                f'<span class="badge">Score: {s.credibility_score or 0.8:.1f}</span><br>'
                f'<small>{s.snippet or ""}</small></li>'
                for s in sources
            ])
            import html
            content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Market Research: {html.escape(research.question)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.6; color: #1e293b; max-width: 900px; margin: 40px auto; padding: 0 20px; }}
  h1 {{ color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }}
  h2 {{ color: #1e3a8a; margin-top: 30px; }}
  .meta {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin: 20px 0; }}
  .meta-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }}
  .exec-summary {{ background: #eff6ff; border-left: 4px solid #3b82f6; padding: 18px; border-radius: 4px; margin: 25px 0; }}
  .badge {{ background: #22c55e; color: white; padding: 2px 8px; border-radius: 12px; font-size: 11px; }}
  ul.sources-list li {{ margin-bottom: 14px; }}
  @media print {{ body {{ margin: 0; padding: 0; }} }}
</style>
</head>
<body>
  <h1>Market Research & Strategic Report</h1>
  <div class="meta">
    <div class="meta-grid">
      <div><strong>Research Topic:</strong> {html.escape(research.question)}</div>
      <div><strong>Research Type:</strong> {research.research_type}</div>
      <div><strong>Validation Score:</strong> {score:.0%}</div>
      <div><strong>Status:</strong> {research.status.upper()}</div>
    </div>
  </div>

  <div class="exec-summary">
    <h2>Executive Summary</h2>
    <p>{html.escape(exec_summary).replace(chr(10), '<br>')}</p>
  </div>

  <h2>Comprehensive Analysis & Findings</h2>
  <div>{html.escape(final_report).replace(chr(10), '<br>')}</div>

  <h2>Evidence & Verified Sources</h2>
  <ul class="sources-list">{sources_html}</ul>
</body>
</html>"""
            return content, "text/html"

        else:
            import json
            return json.dumps({
                "id": str(research.id),
                "question": research.question,
                "research_type": research.research_type,
                "status": research.status,
                "validation_score": score,
                "report": report_data,
                "sources": [{"title": s.title, "url": s.url, "credibility": s.credibility_score} for s in sources],
            }, indent=2), "application/json"
