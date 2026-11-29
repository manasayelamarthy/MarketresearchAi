"""
Main FastAPI application entry point.
Configures app lifecycle, middleware, routers, and exception handlers.
"""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.core import setup_logging, get_logger
from app.core.exceptions import MarketResearchError
from app.database import init_db, close_db

# Initialize logging early
setup_logging()
logger = get_logger(__name__)

# Import routers after logging setup
from app.api.v1.router import api_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Application lifespan manager.
    Handles startup and shutdown tasks.
    """
    settings = get_settings()
    logger.info("Starting application", environment="production" if settings.is_production else "development")

    # Startup: Initialize database
    try:
        await init_db()
        logger.info("Database initialized")
    except Exception as e:
        logger.error("Failed to initialize database", error=str(e))
        raise

    # Startup: Create vector store directory
    settings.vector_store_path_obj
    logger.info("Vector store ready", path=settings.vector_store_path)

    # Startup: Initialize tools in registry
    from app.tools.registry import initialize_default_tools
    from app.services.rag_service import get_rag_service
    initialize_default_tools(rag_service=get_rag_service())
    logger.info("Tools initialized in registry")

    yield

    # Shutdown: Close database connections
    logger.info("Shutting down application")
    await close_db()
    logger.info("Database connections closed")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="Multi-Agent Market Research System",
        description="AI-powered market research and business decision platform",
        version="1.0.0",
        docs_url="/docs" if not settings.is_production else None,
        redoc_url="/redoc" if not settings.is_production else None,
        openapi_url="/openapi.json" if not settings.is_production else None,
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if not settings.is_production else ["https://yourdomain.com"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Request logging middleware
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start_time = time.time()
        logger.info(
            "Request started",
            method=request.method,
            path=request.url.path,
            client=request.client.host if request.client else "unknown",
        )

        try:
            response: Response = await call_next(request)
            process_time = time.time() - start_time
            logger.info(
                "Request completed",
                method=request.method,
                path=request.url.path,
                status_code=response.status_code,
                duration_ms=round(process_time * 1000, 2),
            )
            return response
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(
                "Request failed",
                method=request.method,
                path=request.url.path,
                error=str(e),
                duration_ms=round(process_time * 1000, 2),
            )
            raise

    # Exception handlers
    @app.exception_handler(MarketResearchError)
    async def market_research_exception_handler(request: Request, exc: MarketResearchError):
        """Handle custom application exceptions."""
        logger.warning(
            "Application error",
            code=exc.code,
            message=exc.message,
            path=request.url.path,
            details=exc.details,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_dict(),
        )

    @app.exception_handler(Exception)
    async def general_exception_handler(request: Request, exc: Exception):
        """Handle unexpected exceptions."""
        logger.error(
            "Unhandled exception",
            path=request.url.path,
            error=str(exc),
            exc_info=True,
        )
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An unexpected error occurred",
                    "details": {},
                }
            },
        )

    # Health check endpoint (no auth, no rate limit)
    @app.get("/health", tags=["Health"])
    async def health_check():
        """Health check endpoint for load balancers."""
        return {
            "status": "healthy",
            "service": "market-research-ai",
            "version": "1.0.0",
        }

    @app.get("/health/ready", tags=["Health"])
    async def readiness_check():
        """Readiness check - verifies dependencies."""
        # Could add database connectivity check here
        return {"status": "ready"}

    # Include API router
    app.include_router(api_router, prefix="/api/v1")

    # Static files and Web Dashboard
    from pathlib import Path
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse

    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/app", include_in_schema=False)
    @app.get("/", include_in_schema=False)
    async def serve_ui():
        index_file = static_dir / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return {
            "message": "Market Research AI Backend is running",
            "docs": "/docs",
            "health": "/health",
        }

    return app


# Create app instance
app = create_app()


# Import time for middleware
import time