"""
Tests for specialized research agents.
"""
import pytest
from app.agents.base import AgentState
from app.agents.researcher import ResearcherAgent
from app.agents.analyst import AnalystAgent
from app.agents.strategist import StrategistAgent
from app.agents.critic import CriticAgent
from app.agents.orchestrator import OrchestratorAgent


@pytest.mark.asyncio
async def test_researcher_agent():
    agent = ResearcherAgent()
    state = AgentState(
        research_id="test_res_1",
        question="Market size for autonomous AI agents in healthcare",
        research_type="market_analysis",
        max_sources=3,
    )
    res_state = await agent.process(state)
    assert res_state.current_agent == "researcher"
    assert len(res_state.sources) > 0
    assert len(res_state.raw_data) > 0


@pytest.mark.asyncio
async def test_analyst_agent():
    agent = AnalystAgent()
    state = AgentState(
        research_id="test_res_2",
        question="Market size for autonomous AI agents",
        raw_data=[
            {
                "source_index": 0,
                "claim": "Healthcare AI market projected to reach $45B by 2030",
                "evidence": "CAGR 28% growth cited in market report",
                "category": "market_size",
                "confidence": 0.9,
            },
            {
                "source_index": 1,
                "claim": "Enterprise adoption slowed by compliance hurdles",
                "evidence": "HIPAA compliance requirement",
                "category": "regulatory",
                "confidence": 0.85,
            }
        ]
    )
    res_state = await agent.process(state)
    assert res_state.current_agent == "analyst"
    assert len(res_state.findings) > 0


@pytest.mark.asyncio
async def test_strategist_agent():
    agent = StrategistAgent()
    state = AgentState(
        research_id="test_res_3",
        question="Strategy for healthcare AI startup",
        insights=["Enterprise buyers prioritize HIPAA certification over advanced features."],
        findings=[{"category": "market_size", "finding": "$45B market opportunity"}],
    )
    res_state = await agent.process(state)
    assert res_state.current_agent == "strategist"
    assert len(res_state.recommendations) > 0
    assert res_state.strategy != ""


@pytest.mark.asyncio
async def test_critic_agent():
    agent = CriticAgent()
    state = AgentState(
        research_id="test_res_4",
        question="Critic evaluation test",
        sources=[
            {"title": "Global Tech Report", "url": "https://tech.gov/stat", "credibility_score": 0.9, "source_type": "web"},
            {"title": "Financial Insights", "url": "https://sec.gov/filing", "credibility_score": 0.95, "source_type": "financial"},
            {"title": "Industry Whitepaper", "url": "https://analysts.org", "credibility_score": 0.85, "source_type": "document"},
        ],
        findings=[{"category": "market_size", "finding": "Rapid growth with high validation"}],
        recommendations=[{"action": "Deploy MVP", "priority": "high"}],
    )
    res_state = await agent.process(state)
    assert res_state.current_agent == "critic"
    assert res_state.validation_score > 0.0
    assert isinstance(res_state.critiques, list)


@pytest.mark.asyncio
async def test_orchestrator_agent():
    agent = OrchestratorAgent()
    state = AgentState(
        research_id="test_res_5",
        question="Orchestration synthesis test",
        sources=[{"title": "Source 1", "url": "https://example.com/1", "source_type": "web", "credibility_score": 0.8}],
        findings=[{"category": "market", "finding": "Strong market demand with high margins"}],
        insights=["Modular architectures win faster adoption."],
        recommendations=[{"action": "Build prototype", "priority": "high", "time_horizon": "immediate"}],
        validation_score=0.88,
    )
    res_state = await agent.process(state)
    assert res_state.current_agent == "orchestrator"
    assert res_state.executive_summary != ""
    assert res_state.final_report != ""
