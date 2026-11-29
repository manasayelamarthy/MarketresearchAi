"""
Integration tests for FastAPI endpoints.
"""
import pytest


@pytest.mark.asyncio
async def test_health_endpoints(app_client):
    res = await app_client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "healthy"

    res_ready = await app_client.get("/health/ready")
    assert res_ready.status_code == 200
    assert res_ready.json()["status"] == "ready"


@pytest.mark.asyncio
async def test_research_lifecycle(app_client):
    # 1. Create research
    create_payload = {
        "question": "What is the global market potential of enterprise AI agent copilots?",
        "research_type": "market_analysis",
        "max_sources": 4,
        "context": "Seed-stage enterprise B2B SaaS startup",
    }
    create_res = await app_client.post("/api/v1/research", json=create_payload)
    assert create_res.status_code == 201
    research_data = create_res.json()
    res_id = research_data["id"]
    assert research_data["status"] == "pending"

    # 2. Get research
    get_res = await app_client.get(f"/api/v1/research/{res_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == res_id

    # 3. List research
    list_res = await app_client.get("/api/v1/research")
    assert list_res.status_code == 200
    assert list_res.json()["total"] >= 1

    # 4. Start research
    start_res = await app_client.post(f"/api/v1/research/{res_id}/start")
    assert start_res.status_code == 200
    assert start_res.json()["status"] == "in_progress"

    # 5. Export report (HTML / Markdown)
    export_html = await app_client.get(f"/api/v1/research/{res_id}/export?format=html")
    assert export_html.status_code == 200
    assert "<!DOCTYPE html>" in export_html.text

    export_md = await app_client.get(f"/api/v1/research/{res_id}/export?format=markdown")
    assert export_md.status_code == 200
    assert "# Market Research & Business Decision Report" in export_md.text


@pytest.mark.asyncio
async def test_decisions_lifecycle(app_client):
    # 1. Create decision
    dec_payload = {
        "question": "Which distribution model should we prioritize?",
        "options": [
            {"name": "Product-Led Growth (Self-serve)", "description": "Freemium with in-app upgrade triggers"},
            {"name": "Enterprise Direct Sales", "description": "High ACV with dedicated account executives"},
        ],
        "criteria": [
            {"name": "Time to Revenue", "description": "Speed of cash collection", "weight": 1.5},
            {"name": "Customer LTV", "description": "Expected contract value", "weight": 1.2},
        ],
    }
    create_res = await app_client.post("/api/v1/decisions", json=dec_payload)
    assert create_res.status_code == 201
    dec_data = create_res.json()
    dec_id = dec_data["id"]
    assert dec_data["status"] == "pending"

    # 2. Get decision
    get_res = await app_client.get(f"/api/v1/decisions/{dec_id}")
    assert get_res.status_code == 200
    assert get_res.json()["id"] == dec_id

    # 3. List decisions
    list_res = await app_client.get("/api/v1/decisions")
    assert list_res.status_code == 200
    assert list_res.json()["total"] >= 1

    # 4. Start decision
    start_dec = await app_client.post(f"/api/v1/decisions/{dec_id}/start")
    assert start_dec.status_code == 200
    assert start_dec.json()["status"] == "in_progress"


@pytest.mark.asyncio
async def test_rag_endpoints(app_client):
    # 1. Add documents
    doc_payload = {
        "documents": [
            {
                "id": "doc_fin_1",
                "text": "Cybersecurity compliance demands for healthcare have surged 40% in Q3 2026.",
                "metadata": {"category": "healthcare", "year": 2026},
            }
        ]
    }
    add_res = await app_client.post("/api/v1/rag/documents", json=doc_payload)
    assert add_res.status_code == 201
    assert add_res.json()["added_count"] == 1

    # 2. Semantic search
    search_res = await app_client.post("/api/v1/rag/search", json={"query": "healthcare compliance surge", "k": 3})
    assert search_res.status_code == 200
    results = search_res.json()
    assert len(results) >= 1
    assert "compliance" in results[0]["text"].lower()


@pytest.mark.asyncio
async def test_chat_endpoints(app_client):
    # 1. Create chat session
    chat_create = await app_client.post("/api/v1/chat/sessions", json={"title": "Test Strategy Session"})
    assert chat_create.status_code == 201
    session_id = chat_create.json()["id"]

    # 2. Send message
    msg_res = await app_client.post(
        f"/api/v1/chat/sessions/{session_id}/messages",
        json={"content": "What are the key customer acquisition channels for enterprise AI?"}
    )
    assert msg_res.status_code == 201
    data = msg_res.json()
    assert data["role"] == "assistant"
    assert len(data["content"]) > 10

    # 3. List messages
    msgs_res = await app_client.get(f"/api/v1/chat/sessions/{session_id}/messages")
    assert msgs_res.status_code == 200
    assert len(msgs_res.json()) >= 2  # user + assistant
