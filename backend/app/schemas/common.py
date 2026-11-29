"""
Common Pydantic schemas used across the API.
"""
from datetime import datetime
from typing import Any, Generic, Optional, TypeVar
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ConfigDict


class TimestampMixin(BaseModel):
    """Mixin for created/updated timestamps."""
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class IDMixin(BaseModel):
    """Mixin for UUID primary key."""
    id: UUID = Field(default_factory=uuid4)


# Generic response wrapper
T = TypeVar("T")


class ResponseBase(BaseModel):
    """Base response model."""
    success: bool = True
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class SuccessResponse(ResponseBase, Generic[T]):
    """Successful response with data."""
    data: T
    message: Optional[str] = None


class ErrorResponse(ResponseBase):
    """Error response."""
    success: bool = False
    error: dict = Field(default_factory=dict)


class PaginationParams(BaseModel):
    """Pagination query parameters."""
    page: int = Field(default=1, ge=1, description="Page number")
    page_size: int = Field(default=20, ge=1, le=100, description="Items per page")

    @property
    def offset(self) -> int:
        return (self.page - 1) * self.page_size

    @property
    def limit(self) -> int:
        return self.page_size


class PaginatedResponse(BaseModel, Generic[T]):
    """Paginated response wrapper."""
    items: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int

    @classmethod
    def create(cls, items: list[T], total: int, params: PaginationParams) -> "PaginatedResponse[T]":
        return cls(
            items=items,
            total=total,
            page=params.page,
            page_size=params.page_size,
            total_pages=(total + params.page_size - 1) // params.page_size,
        )


# Request/Response envelopes
class BaseRequest(BaseModel):
    """Base request model with optional request ID for tracing."""
    request_id: Optional[UUID] = Field(default_factory=uuid4)


class BaseResponse(BaseModel):
    """Base response model with request ID for tracing."""
    request_id: UUID
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# Filtering and sorting
class SortParams(BaseModel):
    """Sorting parameters."""
    sort_by: Optional[str] = None
    sort_order: str = Field(default="asc", pattern="^(asc|desc)$")


class FilterParams(BaseModel):
    """Generic filter parameters."""
    filters: dict[str, Any] = Field(default_factory=dict)