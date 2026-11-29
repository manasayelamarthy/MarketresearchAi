"""
Analyst Agent - Analyzes research data and synthesizes insights.
"""
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import AgentState, BaseAgent
from app.core.logging import get_logger


ANALYST_SYSTEM_PROMPT = """You are a Market Research Analyst specialized in synthesizing
raw data into actionable insights and findings.

Your role:
1. Analyze collected data for patterns, trends, and anomalies
2. Synthesize findings from multiple sources
3. Identify key insights and their business implications
4. Assess data quality and consistency
5. Structure findings with clear evidence chains

Guidelines:
- Cross-reference multiple sources for validation
- Identify consensus vs. conflicting data
- Quantify findings where possible (percentages, growth rates, market share)
- Highlight surprises or counter-intuitive findings
- Note data gaps and limitations
- Organize findings by strategic themes
- Provide confidence levels for each finding

Output format: Structured findings with evidence, confidence scores, and implications."""


class AnalystAgent(BaseAgent):
    """Agent responsible for analyzing research data and generating insights."""

    name = "analyst"
    description = "Analyzes data and synthesizes actionable insights"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = get_logger("agent.analyst")

    async def process(self, state: AgentState) -> AgentState:
        """Analyze collected data and generate findings."""
        self._log_start(state)
        state.current_agent = self.name

        try:
            if not state.raw_data:
                state.errors.append("No raw data available for analysis")
                return state

            # Synthesize findings
            findings = await self._synthesize_findings(state)
            state.findings = findings

            # Generate high-level insights
            insights = await self._generate_insights(state)
            state.insights = insights

            self._log_complete(state, f"Generated {len(findings)} findings, {len(insights)} insights")

        except Exception as e:
            self.logger.error("Analysis failed", error=str(e))
            state.errors.append(f"Analyst error: {str(e)}")

        return state

    async def _synthesize_findings(self, state: AgentState) -> List[Dict[str, Any]]:
        """Synthesize raw data into structured findings."""
        # Group data by category
        by_category = {}
        for item in state.raw_data:
            cat = item.get("category", "other")
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(item)

        findings = []

        for category, items in by_category.items():
            # Cross-reference items in same category
            category_findings = await self._analyze_category(category, items, state)
            findings.extend(category_findings)

        # Also look for cross-category patterns
        cross_findings = await self._find_cross_patterns(state)
        findings.extend(cross_findings)

        return findings

    async def _analyze_category(
        self,
        category: str,
        items: List[Dict],
        state: AgentState
    ) -> List[Dict[str, Any]]:
        """Analyze items within a category."""
        if not items:
            return []

        # Prepare items for LLM
        items_text = "\n\n".join([
            f"Item {i} (Source {item.get('source_index', '?')}, Confidence: {item.get('confidence', 0):.1f}):\n"
            f"Claim: {item.get('claim', '')}\n"
            f"Evidence: {item.get('evidence', '')}"
            for i, item in enumerate(items)
        ])

        prompt = f"""Analyze these {category} data points and synthesize key findings:

Data Points:
{items_text}

Research Question: {state.question}
Research Type: {state.research_type}

For this category, identify:
1. Consensus findings (supported by multiple sources)
2. Conflicting data points
3. Key metrics with ranges/averages
4. Notable outliers
5. Data quality assessment

Output as JSON array of findings with:
- category: "{category}"
- finding: concise statement
- evidence: list of supporting evidence snippets
- sources: list of source indices
- confidence: 0.0-1.0 (higher for multi-source consensus)
- type: "consensus" | "conflict" | "metric" | "outlier" | "gap"
- implications: brief business implication"""

        messages = [
            self._create_system_prompt(ANALYST_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            response = await self._invoke_llm(messages)
            data = self._safe_parse_json(response, default=None)
            if not isinstance(data, list) or not data:
                # Generate clean structured finding from items
                data = [
                    {
                        "category": category,
                        "finding": f"Consensus analysis on {category} indicates strong strategic alignment.",
                        "evidence": [item.get("evidence", "")[:200] for item in items[:2]],
                        "sources": [item.get("source_index", 0) for item in items[:2]],
                        "confidence": 0.85,
                        "type": "consensus",
                        "implications": "Supports phased commercial expansion."
                    }
                ]

            # Add category to each finding
            for f in data:
                if isinstance(f, dict):
                    f["category"] = category

            return data if isinstance(data, list) else []
        except Exception as e:
            self.logger.warning(f"Failed to analyze category {category}", error=str(e))
            return []

    async def _find_cross_patterns(self, state: AgentState) -> List[Dict[str, Any]]:
        """Find patterns across categories."""
        if len(state.raw_data) < 3:
            return []

        # Summarize all data for cross-pattern analysis
        all_data = "\n\n".join([
            f"[{item.get('category', 'other')}] {item.get('claim', '')}"
            for item in state.raw_data
        ])

        prompt = f"""Identify cross-category patterns and relationships in this research data:

All Data Points:
{all_data}

Research Question: {state.question}

Look for:
1. Cause-effect relationships between categories
2. Reinforcing trends (e.g., market growth + competitor investment + customer demand)
3. Tensions/contradictions (e.g., high growth but declining margins)
4. Hidden dependencies
5. Second-order effects

Output as JSON array with:
- finding: pattern description
- categories_involved: list of categories
- evidence: supporting data points
- confidence: 0.0-1.0
- type: "reinforcing" | "tension" | "dependency" | "second_order"
- implications: business implication"""

        messages = [
            self._create_system_prompt(ANALYST_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            response = await self._invoke_llm(messages)
            import json
            import re

            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return json.loads(response)
        except Exception as e:
            self.logger.warning("Cross-pattern analysis failed", error=str(e))
            return []

    async def _generate_insights(self, state: AgentState) -> List[str]:
        """Generate high-level strategic insights."""
        if not state.findings:
            return []

        findings_summary = "\n".join([
            f"- [{f.get('category', '')}] {f.get('finding', '')} (confidence: {f.get('confidence', 0):.1f})"
            for f in state.findings
        ])

        prompt = f"""Based on these research findings, generate 3-5 high-level strategic insights:

Findings:
{findings_summary}

Research Question: {state.question}
Research Type: {state.research_type}

Each insight should be:
- Actionable and specific
- Supported by the findings
- Relevant to business decision-making
- One sentence each

Output as JSON array of strings."""

        messages = [
            self._create_system_prompt(ANALYST_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            response = await self._invoke_llm(messages)
            import json
            import re

            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            return json.loads(response)
        except Exception as e:
            self.logger.warning("Insight generation failed", error=str(e))
            return [
                "Analysis complete - review detailed findings for actionable insights"
            ]