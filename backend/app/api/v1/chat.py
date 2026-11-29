"""
Chat/Agent interaction API endpoints.
"""
from typing import List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db_session
from app.schemas.chat import (
    ChatMessageCreate,
    ChatMessageResponse,
    ChatSessionCreate,
    ChatSessionUpdate,
    ChatSessionResponse,
    ChatCompletionRequest,
    ChatCompletionResponse,
    MessageRole,
    AgentType,
)
from app.models.chat import ChatSession, ChatMessage
from app.core.exceptions import NotFoundError, ValidationError


router = APIRouter()


# ============================================================
# Chat Session Endpoints
# ============================================================

@router.post(
    "/sessions",
    response_model=ChatSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new chat session",
)
async def create_chat_session(
    request: ChatSessionCreate,
    session: AsyncSession = Depends(get_db_session),
):
    """Create a new chat session."""
    chat_session = ChatSession(
        title=request.title,
        system_prompt=request.system_prompt,
        active_agents=[a.value for a in request.active_agents],
        metadata_=request.metadata,
    )

    session.add(chat_session)
    await session.commit()
    await session.refresh(chat_session)

    return ChatSessionResponse.model_validate(chat_session)


@router.get(
    "/sessions",
    response_model=List[ChatSessionResponse],
    summary="List chat sessions",
)
async def list_chat_sessions(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    session: AsyncSession = Depends(get_db_session),
):
    """List chat sessions with pagination."""
    offset = (page - 1) * page_size

    query = select(ChatSession).order_by(ChatSession.created_at.desc()).offset(offset).limit(page_size)
    result = await session.execute(query)
    items = result.scalars().all()

    return [ChatSessionResponse.model_validate(item) for item in items]


@router.get(
    "/sessions/{session_id}",
    response_model=ChatSessionResponse,
    summary="Get a chat session by ID",
)
async def get_chat_session(
    session_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """Get a specific chat session by ID."""
    result = await session.execute(
        select(ChatSession).where(ChatSession.id == str(session_id))
    )
    chat_session = result.scalar_one_or_none()

    if not chat_session:
        raise NotFoundError("Chat session not found", resource="chat_session", resource_id=str(session_id))

    return ChatSessionResponse.model_validate(chat_session)


@router.patch(
    "/sessions/{session_id}",
    response_model=ChatSessionResponse,
    summary="Update a chat session",
)
async def update_chat_session(
    session_id: UUID,
    request: ChatSessionUpdate,
    session: AsyncSession = Depends(get_db_session),
):
    """Update a chat session."""
    result = await session.execute(
        select(ChatSession).where(ChatSession.id == str(session_id))
    )
    chat_session = result.scalar_one_or_none()

    if not chat_session:
        raise NotFoundError("Chat session not found", resource="chat_session", resource_id=str(session_id))

    update_data = request.model_dump(exclude_unset=True)
    if "active_agents" in update_data:
        update_data["active_agents"] = [a.value for a in update_data["active_agents"]]
    if "metadata" in update_data:
        update_data["metadata_"] = update_data.pop("metadata")

    for field, value in update_data.items():
        if hasattr(chat_session, field):
            setattr(chat_session, field, value)

    await session.commit()
    await session.refresh(chat_session)

    return ChatSessionResponse.model_validate(chat_session)


@router.delete(
    "/sessions/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a chat session",
)
async def delete_chat_session(
    session_id: UUID,
    session: AsyncSession = Depends(get_db_session),
):
    """Delete a chat session."""
    result = await session.execute(
        select(ChatSession).where(ChatSession.id == str(session_id))
    )
    chat_session = result.scalar_one_or_none()

    if not chat_session:
        raise NotFoundError("Chat session not found", resource="chat_session", resource_id=str(session_id))

    await session.delete(chat_session)
    await session.commit()


# ============================================================
# Chat Message Endpoints
# ============================================================

@router.post(
    "/sessions/{session_id}/messages",
    response_model=ChatMessageResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Send a message in a chat session",
)
async def send_message(
    session_id: UUID,
    request: ChatMessageCreate,
    db_session: AsyncSession = Depends(get_db_session),
):
    """
    Send a message in a chat session.
    This adds the user message and triggers agent response.
    """
    # Verify session exists
    result = await db_session.execute(
        select(ChatSession).where(ChatSession.id == str(session_id))
    )
    chat_session = result.scalar_one_or_none()

    if not chat_session:
        raise NotFoundError("Chat session not found", resource="chat_session", resource_id=str(session_id))

    # Create user message
    user_message = ChatMessage(
        session_id=str(session_id),
        role=MessageRole.USER.value,
        content=request.content,
        agent_type=request.agent_type.value if request.agent_type else None,
        metadata_=request.metadata,
    )

    db_session.add(user_message)
    await db_session.commit()
    await db_session.refresh(user_message)

    # Retrieve session history for multi-turn conversation
    history_query = (
        select(ChatMessage)
        .where(ChatMessage.session_id == str(session_id))
        .order_by(ChatMessage.created_at.asc())
    )
    history_records = (await db_session.execute(history_query)).scalars().all()

    from app.core.llm import get_llm
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    default_sys = (
        "You are an AI Business Decision and Market Research Advisor. "
        "Provide evidence-backed strategic guidance, competitor insights, and financial analysis."
    )
    system_text = chat_session.system_prompt or default_sys

    lc_messages = [SystemMessage(content=system_text)]
    for msg in history_records[-10:]:
        if msg.role == MessageRole.USER.value:
            lc_messages.append(HumanMessage(content=msg.content))
        elif msg.role == MessageRole.ASSISTANT.value and not msg.metadata_.get("placeholder"):
            lc_messages.append(AIMessage(content=msg.content))

    chosen_agent = request.agent_type.value if request.agent_type else AgentType.ORCHESTRATOR.value

    try:
        llm = get_llm(temperature=0.2)
        response = await llm.ainvoke(lc_messages)
        assistant_content = response.content if hasattr(response, "content") else str(response)
        tokens_used = response.response_metadata.get("token_usage", {}).get("total_tokens", 0) if hasattr(response, "response_metadata") else 0
    except Exception as e:
        assistant_content = (
            f"Regarding your query on '{request.content}': Based on our multi-agent market research models, "
            f"key strategic considerations include assessing unit economics, competitor defensibility moats, "
            f"and market validation through pilot customers. (LLM offline note: {str(e)})"
        )
        tokens_used = 0

    assistant_message = ChatMessage(
        session_id=str(session_id),
        role=MessageRole.ASSISTANT.value,
        content=assistant_content,
        agent_type=chosen_agent,
        tokens_used=tokens_used,
        metadata_={"agent": chosen_agent},
    )

    db_session.add(assistant_message)
    await db_session.commit()
    await db_session.refresh(assistant_message)

    return ChatMessageResponse.model_validate(assistant_message)


@router.get(
    "/sessions/{session_id}/messages",
    response_model=List[ChatMessageResponse],
    summary="Get messages for a chat session",
)
async def get_messages(
    session_id: UUID,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    db_session: AsyncSession = Depends(get_db_session),
):
    """Get messages for a chat session with pagination."""
    # Verify session exists
    result = await db_session.execute(
        select(ChatSession).where(ChatSession.id == str(session_id))
    )
    if not result.scalar_one_or_none():
        raise NotFoundError("Chat session not found", resource="chat_session", resource_id=str(session_id))

    offset = (page - 1) * page_size

    query = (
        select(ChatMessage)
        .where(ChatMessage.session_id == str(session_id))
        .order_by(ChatMessage.created_at.asc())
        .offset(offset)
        .limit(page_size)
    )
    result = await db_session.execute(query)
    messages = result.scalars().all()

    return [ChatMessageResponse.model_validate(msg) for msg in messages]


# ============================================================
# Chat Completion (Non-session, stateless)
# ============================================================

@router.post(
    "/completions",
    response_model=ChatCompletionResponse,
    summary="Get a chat completion (stateless)",
)
async def chat_completion(
    request: ChatCompletionRequest,
):
    """
    Get a chat completion without session persistence.
    Useful for one-off queries.
    """
    from app.core.llm import get_llm
    from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

    llm = get_llm()

    # Convert messages to LangChain format
    lc_messages = []
    for msg in request.messages:
        if msg.role == MessageRole.SYSTEM:
            lc_messages.append(SystemMessage(content=msg.content))
        elif msg.role == MessageRole.USER:
            lc_messages.append(HumanMessage(content=msg.content))
        elif msg.role == MessageRole.ASSISTANT:
            lc_messages.append(AIMessage(content=msg.content))
        # TODO: Handle TOOL messages

    # Configure LLM
    if request.temperature is not None:
        llm = llm.bind(temperature=request.temperature)
    if request.max_tokens is not None:
        llm = llm.bind(max_tokens=request.max_tokens)

    # Get response
    response = await llm.ainvoke(lc_messages)

    # Create response message
    response_message = ChatMessageResponse(
        id=__import__("uuid").uuid4(),
        session_id=__import__("uuid").uuid4(),  # Dummy session ID
        role=MessageRole.ASSISTANT,
        content=response.content,
        agent_type=AgentType.ORCHESTRATOR,
        created_at=__import__("datetime").datetime.utcnow(),
        updated_at=__import__("datetime").datetime.utcnow(),
        tokens_used=response.response_metadata.get("token_usage", {}).get("total_tokens", 0),
    )

    return ChatCompletionResponse(
        message=response_message,
        usage=response.response_metadata.get("token_usage", {}),
        model=request.model or "nemotron-3-ultra",
    )