"""
Tests for LangGraph workflows (ResearchGraph & DecisionGraph).
"""
import pytest
from app.workflows.research_graph import create_research_graph, create_initial_state
from app.workflows.decision_graph import create_decision_graph, create_initial_decision_state


def test_research_graph_creation():
    graph = create_research_graph()
    assert graph is not None
    state = create_initial_state(question="Test research question")
    assert state["question"] == "Test research question"
    assert state["iteration"] == 0


def test_decision_graph_creation():
    graph = create_decision_graph()
    assert graph is not None
    state = create_initial_decision_state(
        decision_question="Choose between cloud A and cloud B",
        options=[{"name": "Cloud A"}, {"name": "Cloud B"}],
        criteria=[{"name": "Cost", "weight": 1.0}],
    )
    assert state["decision_question"] == "Choose between cloud A and cloud B"
    assert len(state["options"]) == 2
    assert len(state["criteria"]) == 1
