"""
Chat/Agent interaction schemas.
"""
from datetime import datetime
from enum import Enum
from typing import Any, Optional, List, Dict
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict, AliasChoices

from app.schemas.common import IDMixin, TimestampMixin


class MessageRole(str, Enum):
    """Message role in conversation."""
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class AgentType(str, Enum):
    """Available agent types."""
    RESEARCHER = "researcher"
    ANALYST = "analyst"
    STRATEGIST = "strategist"
    CRITIC = "critic"
    ORCHESTRATOR = "orchestrator"


class ChatMessageBase(BaseModel):
    """Base chat message."""
    role: MessageRole = MessageRole.USER
    content: str = Field(..., min_length=1, max_length=50000)
    agent_type: Optional[AgentType] = None
    metadata: Dict[str, Any] = Field(default_factory=dict, validation_alias=AliasChoices("metadata_", "metadata"))


class ChatMessageCreate(ChatMessageBase):
    """Request to send a message."""
    session_id: Optional[UUID] = None


class ChatMessageResponse(ChatMessageBase, IDMixin, TimestampMixin):
    """Chat message response."""
    session_id: UUID
    tokens_used: int = 0

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class ChatSessionBase(BaseModel):
    """Base chat session."""
    title: Optional[str] = Field(default=None, max_length=200)
    system_prompt: Optional[str] = None
    active_agents: List[AgentType] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict, validation_alias=AliasChoices("metadata_", "metadata"))


class ChatSessionCreate(ChatSessionBase):
    """Request to create a chat session."""
    pass


class ChatSessionUpdate(BaseModel):
    """Request to update a chat session."""
    title: Optional[str] = Field(default=None, max_length=200)
    active_agents: Optional[List[AgentType]] = None
    metadata: Optional[Dict[str, Any]] = None


class ChatSessionResponse(ChatSessionBase, IDMixin, TimestampMixin):
    """Chat session response."""
    message_count: int = 0
    last_message_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True, populate_by_name=True)


class ChatCompletionRequest(BaseModel):
    """Request for chat completion (non-streaming)."""
    messages: List[ChatMessageBase]
    model: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, gt=0)
    stream: bool = False


class ChatCompletionResponse(BaseModel):
    """Chat completion response."""
    message: ChatMessageResponse
    usage: Dict[str, int] = Field(default_factory=dict)
    model: str


class ChatStreamEvent(BaseModel):
    """Server-sent event for streaming chat."""
    event: str  # "token", "done", "error", "tool_call"
    data: Any
    session_id: UUID
    message_id: Optional[UUID] = None


class ToolCall(BaseModel):
    """Tool call information."""
    name: str
    arguments: Dict[str, Any]
    call_id: str


class ToolResult(BaseModel):
    """Tool execution result."""
    call_id: str
    name: str
    result: Any
    error: Optional[str] = None