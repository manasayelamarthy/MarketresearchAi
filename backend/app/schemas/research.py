"""
Research-specific Pydantic schemas.
"""
from datetime import datetime
from enum import Enum
from typing import Any, Optional, List, Dict, Union
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict, HttpUrl

from app.schemas.common import IDMixin, TimestampMixin, PaginationParams


class ResearchStatus(str, Enum):
    """Status of a research session."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ResearchType(str, Enum):
    """Type of research to perform."""
    MARKET_ANALYSIS = "market_analysis"
    COMPETITOR_ANALYSIS = "competitor_analysis"
    TREND_ANALYSIS = "trend_analysis"
    CUSTOMER_RESEARCH = "customer_research"
    PRODUCT_RESEARCH = "product_research"
    FINANCIAL_ANALYSIS = "financial_analysis"
    CUSTOM = "custom"


class SourceType(str, Enum):
    """Type of data source."""
    WEB = "web"
    DOCUMENT = "document"
    DATABASE = "database"
    API = "api"
    NEWS = "news"
    SOCIAL_MEDIA = "social_media"
    ACADEMIC = "academic"
    FINANCIAL = "financial"


# Request schemas
class ResearchRequestBase(BaseModel):
    """Base research request."""
    question: str = Field(..., min_length=10, max_length=5000, description="Research question")
    research_type: ResearchType = Field(default=ResearchType.MARKET_ANALYSIS)
    context: Optional[str] = Field(default=None, max_length=10000, description="Additional context")
    max_sources: int = Field(default=10, ge=1, le=50, description="Maximum sources to use")
    max_iterations: int = Field(default=3, ge=1, le=10, description="Maximum research iterations")
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0, description="LLM temperature override")


class ResearchCreateRequest(ResearchRequestBase):
    """Request to create a new research session."""
    pass


class ResearchUpdateRequest(BaseModel):
    """Request to update a research session."""
    question: Optional[str] = Field(default=None, min_length=10, max_length=5000)
    context: Optional[str] = Field(default=None, max_length=10000)
    status: Optional[ResearchStatus] = None


class ResearchQueryParams(PaginationParams):
    """Query parameters for listing research sessions."""
    status: Optional[ResearchStatus] = None
    research_type: Optional[ResearchType] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None


# Response schemas
class SourceBase(BaseModel):
    """Base source information."""
    title: str
    url: Optional[HttpUrl] = None
    source_type: SourceType
    credibility_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    snippet: Optional[str] = None


class SourceResponse(SourceBase, IDMixin, TimestampMixin):
    """Source response with metadata."""
    research_id: UUID
    content_hash: Optional[str] = None
    metadata: dict = Field(default_factory=dict)

    model_config = ConfigDict(from_attributes=True)


class ResearchFinding(BaseModel):
    """A single research finding."""
    claim: Optional[str] = ""
    evidence: Optional[Union[List[str], str]] = Field(default_factory=list)
    confidence: Optional[float] = 0.8
    sources: Optional[List[Any]] = Field(default_factory=list)
    category: Optional[str] = "other"
    finding: Optional[str] = ""

    model_config = ConfigDict(extra="allow", from_attributes=True)


class ResearchReport(BaseModel):
    """Complete research report."""
    executive_summary: Optional[str] = ""
    final_report: Optional[str] = ""
    detailed_analysis: Optional[str] = ""
    findings: Optional[List[Any]] = Field(default_factory=list)
    key_findings: Optional[List[Any]] = Field(default_factory=list)
    insights: Optional[List[str]] = Field(default_factory=list)
    recommendations: Optional[List[Any]] = Field(default_factory=list)
    strategy: Optional[str] = ""
    critiques: Optional[List[Any]] = Field(default_factory=list)
    validation_score: Optional[float] = 0.0
    limitations: Optional[List[str]] = Field(default_factory=list)
    sources_used: Optional[List[Any]] = Field(default_factory=list)
    generated_at: Optional[datetime] = Field(default_factory=datetime.utcnow)

    model_config = ConfigDict(extra="allow", from_attributes=True)


class ResearchSessionResponse(ResearchRequestBase, IDMixin, TimestampMixin):
    """Research session response."""
    status: ResearchStatus
    report: Optional[Union[ResearchReport, Dict[str, Any]]] = None
    error_message: Optional[str] = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    current_step: Optional[str] = None
    tokens_used: int = 0
    cost_estimate: float = 0.0

    model_config = ConfigDict(from_attributes=True)


class ResearchListResponse(BaseModel):
    """Paginated list of research sessions."""
    items: List[ResearchSessionResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


# Streaming/Progress schemas
class ResearchProgress(BaseModel):
    """Real-time progress update."""
    session_id: UUID
    status: ResearchStatus
    progress: float = Field(ge=0.0, le=1.0)
    current_step: str
    message: Optional[str] = None
    step_number: int
    total_steps: int


class ResearchStreamEvent(BaseModel):
    """Server-sent event for streaming research progress."""
    event: str  # "progress", "finding", "complete", "error"
    data: ResearchProgress | ResearchFinding | ResearchReport | str
    session_id: UUID