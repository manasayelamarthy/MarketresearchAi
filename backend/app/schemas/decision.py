"""
Decision schemas for validation and API serialization.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class DecisionOptionInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)


class DecisionCriteriaInput(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)
    weight: float = Field(default=1.0, ge=0.1, le=10.0)


class DecisionCreateRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)
    options: List[DecisionOptionInput] = Field(..., min_length=2, max_length=10)
    criteria: List[DecisionCriteriaInput] = Field(..., min_length=1, max_length=10)
    context: Optional[str] = Field(default="", max_length=5000)


class DecisionResponse(BaseModel):
    id: UUID
    question: str
    context: Optional[str] = None
    options: List[Dict[str, Any]]
    criteria: List[Dict[str, Any]]
    status: str
    progress: float
    current_step: Optional[str] = None
    recommended_option: Optional[str] = None
    rationale: Optional[str] = None
    confidence: Optional[float] = 0.0
    comparisons: Optional[List[Dict[str, Any]]] = None
    scores: Optional[Dict[str, float]] = None
    risks: Optional[List[Dict[str, Any]]] = None
    mitigations: Optional[List[Dict[str, Any]]] = None
    option_research: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


class DecisionListResponse(BaseModel):
    items: List[DecisionResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
