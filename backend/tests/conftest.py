"""
Pytest fixtures and configuration.
"""
import asyncio
import os
import sys
import pytest
from httpx import AsyncClient, ASGITransport

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# Set testing environment before app imports
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["SECRET_KEY"] = "test-secret-key-32-characters-long-example"
os.environ["TESTING"] = "true"
os.environ["LLM_PROVIDER"] = "mock"

from app.main import create_app
from app.database import init_db, close_db


@pytest.fixture
async def app_client():
    await init_db()
    app = create_app()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    await close_db()

