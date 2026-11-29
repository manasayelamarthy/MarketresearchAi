"""
Decision session SQLAlchemy model.
"""
import uuid
import sqlalchemy as sa
from sqlalchemy import Float, Index, Integer, String, Text
from sqlalchemy.dialects.sqlite import JSON as SQLiteJSON
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def generate_uuid() -> str:
    """Generate a UUID string."""
    return str(uuid.uuid4())


class DecisionSession(Base):
    """Business Decision Analysis session model."""

    __tablename__ = "decision_sessions"

    # Primary key
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=generate_uuid)

    # Decision parameters
    question: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[str | None] = mapped_column(Text, nullable=True)
    options: Mapped[list] = mapped_column(SQLiteJSON, nullable=False, default=list)
    criteria: Mapped[list] = mapped_column(SQLiteJSON, nullable=False, default=list)

    # Status & progress
    status: Mapped[str] = mapped_column(String(50), nullable=False, default="pending", index=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    current_step: Mapped[str | None] = mapped_column(String(200), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Results
    recommended_option: Mapped[str | None] = mapped_column(String(200), nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True, default=0.0)
    comparisons: Mapped[list | None] = mapped_column(SQLiteJSON, nullable=True)
    scores: Mapped[dict | None] = mapped_column(SQLiteJSON, nullable=True)
    risks: Mapped[list | None] = mapped_column(SQLiteJSON, nullable=True)
    mitigations: Mapped[list | None] = mapped_column(SQLiteJSON, nullable=True)
    option_research: Mapped[dict | None] = mapped_column(SQLiteJSON, nullable=True)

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

    __table_args__ = (
        Index("ix_decision_sessions_status_created", "status", "created_at"),
    )
