"""
Custom exceptions for the Market Research AI application.
Provides structured error handling with appropriate HTTP status codes.
"""
from typing import Any, Dict, Optional


class MarketResearchError(Exception):
    """Base exception for all application errors."""

    def __init__(
        self,
        message: str,
        code: str = "INTERNAL_ERROR",
        status_code: int = 500,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for API responses."""
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "details": self.details,
            }
        }


class LLMError(MarketResearchError):
    """Errors related to LLM operations."""

    def __init__(
        self,
        message: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="LLM_ERROR",
            status_code=502,
            details={**(details or {}), "provider": provider, "model": model},
        )


class DatabaseError(MarketResearchError):
    """Errors related to database operations."""

    def __init__(
        self,
        message: str,
        operation: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="DATABASE_ERROR",
            status_code=500,
            details={**(details or {}), "operation": operation},
        )


class ValidationError(MarketResearchError):
    """Errors related to input validation."""

    def __init__(
        self,
        message: str,
        field: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="VALIDATION_ERROR",
            status_code=422,
            details={**(details or {}), "field": field},
        )


class NotFoundError(MarketResearchError):
    """Resource not found errors."""

    def __init__(
        self,
        message: str,
        resource: Optional[str] = None,
        resource_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="NOT_FOUND",
            status_code=404,
            details={**(details or {}), "resource": resource, "resource_id": resource_id},
        )


class ExternalAPIError(MarketResearchError):
    """Errors from external API calls."""

    def __init__(
        self,
        message: str,
        api_name: Optional[str] = None,
        status_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="EXTERNAL_API_ERROR",
            status_code=502,
            details={**(details or {}), "api_name": api_name, "upstream_status": status_code},
        )


class AuthenticationError(MarketResearchError):
    """Authentication/authorization errors."""

    def __init__(
        self,
        message: str = "Authentication required",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="AUTHENTICATION_ERROR",
            status_code=401,
            details=details,
        )


class AuthorizationError(MarketResearchError):
    """Authorization/permission errors."""

    def __init__(
        self,
        message: str = "Insufficient permissions",
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="AUTHORIZATION_ERROR",
            status_code=403,
            details=details,
        )


class RateLimitError(MarketResearchError):
    """Rate limiting errors."""

    def __init__(
        self,
        message: str = "Rate limit exceeded",
        retry_after: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="RATE_LIMIT_EXCEEDED",
            status_code=429,
            details={**(details or {}), "retry_after": retry_after},
        )


class WorkflowError(MarketResearchError):
    """Errors in workflow execution."""

    def __init__(
        self,
        message: str,
        workflow_name: Optional[str] = None,
        node_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="WORKFLOW_ERROR",
            status_code=500,
            details={
                **(details or {}),
                "workflow_name": workflow_name,
                "node_name": node_name,
            },
        )


class AgentError(MarketResearchError):
    """Errors in agent execution."""

    def __init__(
        self,
        message: str,
        agent_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="AGENT_ERROR",
            status_code=500,
            details={**(details or {}), "agent_name": agent_name},
        )


class RAGError(MarketResearchError):
    """Errors in RAG pipeline."""

    def __init__(
        self,
        message: str,
        stage: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(
            message=message,
            code="RAG_ERROR",
            status_code=500,
            details={**(details or {}), "stage": stage},
        )