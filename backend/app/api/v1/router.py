"""API v1 main router - aggregates all v1 endpoints."""
from fastapi import APIRouter

from app.api.v1.health import router as health_router
from app.api.v1.research import router as research_router
from app.api.v1.chat import router as chat_router
from app.api.v1.rag import router as rag_router
from app.api.v1.decision import router as decision_router

api_router = APIRouter()

# Include sub-routers
api_router.include_router(health_router, prefix="/health", tags=["Health"])
api_router.include_router(research_router, prefix="/research", tags=["Research"])
api_router.include_router(decision_router, prefix="/decisions", tags=["Decisions"])
api_router.include_router(chat_router, prefix="/chat", tags=["Chat"])
api_router.include_router(rag_router, prefix="/rag", tags=["RAG"])