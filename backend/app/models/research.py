"""
Research session SQLAlchemy model.
"""
import uuid
import sqlalchemy as sa
from sqlalchemy import JSON, Enum, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.sqlite import JSON as SQLiteJSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base
from app.schemas.research import ResearchStatus, ResearchType, SourceType


def generate_uuid() -> str:
    """Generate a UUID string."""
    return str(uuid.uuid4())


class ResearchSession(Base):
    """Research session model."""

    __tablename__ = "research_sessions"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)

    # Research parameters
    question: Mapped[str] = mapped_column(Text, nullable=False)
    research_type: Mapped[str] = mapped_column(
        Enum(ResearchType, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
        default=ResearchType.MARKET_ANALYSIS.value,
    )
    context: Mapped[str | None] = mapped_column(Text, nullable=True)
    max_sources: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    max_iterations: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Status and progress
    status: Mapped[str] = mapped_column(
        Enum(ResearchStatus, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
        default=ResearchStatus.PENDING.value,
        index=True,
    )
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    current_step: Mapped[str | None] = mapped_column(String(200), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Results (JSON)
    report: Mapped[dict | None] = mapped_column(SQLiteJSON, nullable=True)
    findings: Mapped[list | None] = mapped_column(SQLiteJSON, nullable=True)
    sources_used: Mapped[list | None] = mapped_column(SQLiteJSON, nullable=True)

    # Metrics
    tokens_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_estimate: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Timestamps
    created_at: Mapped[sa.DateTime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
    )
    updated_at: Mapped[sa.DateTime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )
    started_at: Mapped[sa.DateTime | None] = mapped_column(sa.DateTime(timezone=True), nullable=True)
    completed_at: Mapped[sa.DateTime | None] = mapped_column(sa.DateTime(timezone=True), nullable=True)

    # Relationships
    sources: Mapped[list["ResearchSource"]] = relationship(
        "ResearchSource",
        back_populates="research",
        cascade="all, delete-orphan",
        lazy="selectin",
    )

    # Indexes
    __table_args__ = (
        Index("ix_research_sessions_status_created", "status", "created_at"),
        Index("ix_research_sessions_type_status", "research_type", "status"),
    )

    def __repr__(self) -> str:
        return f"<ResearchSession(id={self.id}, status={self.status}, question={self.question[:50]}...)>"


class ResearchSource(Base):
    """Source document/model for research."""

    __tablename__ = "research_sources"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)
    research_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("research_sessions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Source metadata
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    url: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    source_type: Mapped[str] = mapped_column(
        Enum(SourceType, values_callable=lambda x: [e.value for e in x]),
        nullable=False,
    )
    credibility_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    snippet: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Content
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    content_hash: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)

    # Metadata
    metadata_: Mapped[dict] = mapped_column(SQLiteJSON, nullable=False, default=dict)

    # Timestamps
    created_at: Mapped[sa.DateTime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        nullable=False,
    )

    # Relationship
    research: Mapped["ResearchSession"] = relationship("ResearchSession", back_populates="sources")

    def __repr__(self) -> str:
        return f"<ResearchSource(id={self.id}, title={self.title[:50]}...)>"