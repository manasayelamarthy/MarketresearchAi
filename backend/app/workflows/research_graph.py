"""
Research Workflow - LangGraph workflow for multi-agent market research.
"""
from typing import Any, Dict, List, Optional, TypedDict
from uuid import uuid4

from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from app.agents.base import AgentState
from app.agents.researcher import ResearcherAgent
from app.agents.analyst import AnalystAgent
from app.agents.strategist import StrategistAgent
from app.agents.critic import CriticAgent
from app.agents.orchestrator import OrchestratorAgent
from app.core.logging import get_logger


class ResearchGraphState(TypedDict):
    """State for the research workflow graph."""
    research_id: str
    question: str
    context: str
    research_type: str
    max_sources: int
    max_iterations: int
    temperature: float

    # Agent outputs
    sources: List[Dict[str, Any]]
    raw_data: List[Dict[str, Any]]
    findings: List[Dict[str, Any]]
    insights: List[str]
    recommendations: List[Dict[str, Any]]
    strategy: str
    critiques: List[Dict[str, Any]]
    validation_score: float

    # Final output
    executive_summary: str
    final_report: str

    # Control flow
    current_agent: str
    iteration: int
    errors: List[str]
    metadata: Dict[str, Any]
    should_continue: bool
    quality_gate_passed: bool


def create_initial_state(
    question: str,
    context: str = "",
    research_type: str = "market_analysis",
    max_sources: int = 10,
    max_iterations: int = 3,
    temperature: float = 0.1,
) -> ResearchGraphState:
    """Create initial state for research workflow."""
    return ResearchGraphState(
        research_id=str(uuid4()),
        question=question,
        context=context,
        research_type=research_type,
        max_sources=max_sources,
        max_iterations=max_iterations,
        temperature=temperature,

        sources=[],
        raw_data=[],
        findings=[],
        insights=[],
        recommendations=[],
        strategy="",
        critiques=[],
        validation_score=0.0,

        executive_summary="",
        final_report="",

        current_agent="",
        iteration=0,
        errors=[],
        metadata={},
        should_continue=True,
        quality_gate_passed=False,
    )


def agent_state_to_graph_state(agent_state: AgentState) -> ResearchGraphState:
    """Convert AgentState to ResearchGraphState."""
    return ResearchGraphState(
        research_id=agent_state.research_id,
        question=agent_state.question,
        context=agent_state.context,
        research_type=agent_state.research_type,
        max_sources=agent_state.max_sources,
        max_iterations=agent_state.max_iterations,
        temperature=0.1,

        sources=agent_state.sources,
        raw_data=agent_state.raw_data,
        findings=agent_state.findings,
        insights=agent_state.insights,
        recommendations=agent_state.recommendations,
        strategy=agent_state.strategy,
        critiques=agent_state.critiques,
        validation_score=agent_state.validation_score,

        executive_summary=agent_state.executive_summary,
        final_report=agent_state.final_report,

        current_agent=agent_state.current_agent,
        iteration=agent_state.iteration,
        errors=agent_state.errors,
        metadata=agent_state.metadata,
        should_continue=True,
        quality_gate_passed=agent_state.validation_score >= 0.7,
    )


def graph_state_to_agent_state(graph_state: ResearchGraphState) -> AgentState:
    """Convert ResearchGraphState to AgentState."""
    return AgentState(
        research_id=graph_state["research_id"],
        question=graph_state["question"],
        context=graph_state["context"],
        research_type=graph_state["research_type"],
        max_sources=graph_state["max_sources"],
        max_iterations=graph_state["max_iterations"],

        sources=graph_state["sources"],
        raw_data=graph_state["raw_data"],
        findings=graph_state["findings"],
        insights=graph_state["insights"],
        recommendations=graph_state["recommendations"],
        strategy=graph_state["strategy"],
        critiques=graph_state["critiques"],
        validation_score=graph_state["validation_score"],

        executive_summary=graph_state["executive_summary"],
        final_report=graph_state["final_report"],

        current_agent=graph_state["current_agent"],
        iteration=graph_state["iteration"],
        errors=graph_state["errors"],
        metadata=graph_state["metadata"],
    )


# Initialize agents
researcher_agent = ResearcherAgent()
analyst_agent = AnalystAgent()
strategist_agent = StrategistAgent()
critic_agent = CriticAgent()
orchestrator_agent = OrchestratorAgent()

logger = get_logger("workflows.research")


async def researcher_node(state: ResearchGraphState) -> ResearchGraphState:
    """Researcher agent node."""
    logger.info("Researcher node started", research_id=state["research_id"])

    agent_state = graph_state_to_agent_state(state)
    agent_state.max_sources = state["max_sources"]
    agent_state.iteration = state["iteration"]

    result = await researcher_agent.process(agent_state)

    # Update graph state
    state["sources"] = result.sources
    state["raw_data"] = result.raw_data
    state["errors"].extend(result.errors)
    state["current_agent"] = "researcher"

    logger.info("Researcher node completed", research_id=state["research_id"], sources=len(result.sources))
    return state


async def analyst_node(state: ResearchGraphState) -> ResearchGraphState:
    """Analyst agent node."""
    logger.info("Analyst node started", research_id=state["research_id"])

    agent_state = graph_state_to_agent_state(state)
    agent_state.iteration = state["iteration"]

    result = await analyst_agent.process(agent_state)

    state["findings"] = result.findings
    state["insights"] = result.insights
    state["errors"].extend(result.errors)
    state["current_agent"] = "analyst"

    logger.info("Analyst node completed", research_id=state["research_id"], findings=len(result.findings))
    return state


async def strategist_node(state: ResearchGraphState) -> ResearchGraphState:
    """Strategist agent node."""
    logger.info("Strategist node started", research_id=state["research_id"])

    agent_state = graph_state_to_agent_state(state)
    agent_state.iteration = state["iteration"]

    result = await strategist_agent.process(agent_state)

    state["recommendations"] = result.recommendations
    state["strategy"] = result.strategy
    state["errors"].extend(result.errors)
    state["current_agent"] = "strategist"

    logger.info("Strategist node completed", research_id=state["research_id"], recommendations=len(result.recommendations))
    return state


async def critic_node(state: ResearchGraphState) -> ResearchGraphState:
    """Critic agent node - quality validation."""
    logger.info("Critic node started", research_id=state["research_id"])

    agent_state = graph_state_to_agent_state(state)
    agent_state.iteration = state["iteration"]

    result = await critic_agent.process(agent_state)

    state["critiques"] = result.critiques
    state["validation_score"] = result.validation_score
    state["errors"].extend(result.errors)
    state["current_agent"] = "critic"
    state["quality_gate_passed"] = result.validation_score >= 0.7

    # If quality gate not passed, increment iteration in the node so LangGraph state persists it
    if not state["quality_gate_passed"]:
        state["iteration"] = state.get("iteration", 0) + 1

    logger.info("Critic node completed", research_id=state["research_id"], score=result.validation_score, next_iteration=state["iteration"])
    return state


async def orchestrator_node(state: ResearchGraphState) -> ResearchGraphState:
    """Orchestrator agent node - final report generation."""
    logger.info("Orchestrator node started", research_id=state["research_id"])

    agent_state = graph_state_to_agent_state(state)
    agent_state.iteration = state["iteration"]

    result = await orchestrator_agent.process(agent_state)

    state["executive_summary"] = result.executive_summary
    state["final_report"] = result.final_report
    state["errors"].extend(result.errors)
    state["current_agent"] = "orchestrator"

    logger.info("Orchestrator node completed", research_id=state["research_id"])
    return state


def should_continue_research(state: ResearchGraphState) -> str:
    """Decide whether to continue research iteration or proceed to final report."""
    # Check for errors
    if state.get("errors"):
        logger.warning("Errors detected, proceeding to final report", errors=state["errors"])
        return "orchestrator"

    # Check quality gate
    if state.get("quality_gate_passed"):
        logger.info("Quality gate passed, proceeding to final report")
        return "orchestrator"

    # Check iteration limit
    if state.get("iteration", 0) >= state.get("max_iterations", 3):
        logger.info("Max iterations reached, proceeding to final report", iteration=state.get("iteration", 0))
        return "orchestrator"

    # Continue with another iteration
    logger.info("Quality gate not passed, continuing iteration", iteration=state.get("iteration", 0))
    return "researcher"


def create_research_graph() -> StateGraph:
    """Create the research workflow graph."""

    workflow = StateGraph(ResearchGraphState)

    # Add nodes
    workflow.add_node("researcher", researcher_node)
    workflow.add_node("analyst", analyst_node)
    workflow.add_node("strategist", strategist_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("orchestrator", orchestrator_node)

    # Define edges
    workflow.set_entry_point("researcher")

    workflow.add_edge("researcher", "analyst")
    workflow.add_edge("analyst", "strategist")
    workflow.add_edge("strategist", "critic")

    # Conditional edge from critic
    workflow.add_conditional_edges(
        "critic",
        should_continue_research,
        {
            "researcher": "researcher",
            "orchestrator": "orchestrator",
        }
    )

    workflow.add_edge("orchestrator", END)

    # Compile with checkpointer for persistence
    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


# Convenience function to run the workflow
async def run_research_workflow(
    question: str,
    context: str = "",
    research_type: str = "market_analysis",
    max_sources: int = 10,
    max_iterations: int = 3,
    temperature: float = 0.1,
    config: Optional[Dict] = None,
) -> ResearchGraphState:
    """
    Run the complete research workflow.

    Args:
        question: Research question
        context: Additional context
        research_type: Type of research
        max_sources: Maximum sources to use
        max_iterations: Maximum iterations
        temperature: LLM temperature
        config: LangGraph config (for checkpointer)

    Returns:
        Final workflow state
    """
    graph = create_research_graph()
    initial_state = create_initial_state(
        question=question,
        context=context,
        research_type=research_type,
        max_sources=max_sources,
        max_iterations=max_iterations,
        temperature=temperature,
    )

    if config is None:
        config = {"configurable": {"thread_id": initial_state["research_id"]}}

    final_state = await graph.ainvoke(initial_state, config=config)
    return final_state