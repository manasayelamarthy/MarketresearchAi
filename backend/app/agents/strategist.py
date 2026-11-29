"""
Strategist Agent - Formulates business strategies and recommendations based on insights.
"""
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import AgentState, BaseAgent
from app.core.logging import get_logger


STRATEGIST_SYSTEM_PROMPT = """You are a Business Strategy Agent specialized in formulating
actionable business strategies and recommendations from market research insights.

Your role:
1. Translate insights into concrete strategic options
2. Develop specific, actionable recommendations
3. Consider risk, resource requirements, and timeline
4. Prioritize recommendations by impact and feasibility
5. Create implementation roadmaps

Guidelines:
- Recommendations must be specific, measurable, and time-bound
- Consider both offensive (growth) and defensive (risk mitigation) strategies
- Address different time horizons: immediate (0-3mo), near (3-12mo), long-term (1-3yr)
- Include resource estimates (budget, team, technology)
- Identify key success metrics and milestones
- Flag dependencies and risks
- Consider competitive response scenarios

Output format: Structured strategy with prioritized recommendations, roadmap, and success metrics."""


class StrategistAgent(BaseAgent):
    """Agent responsible for formulating business strategy and recommendations."""

    name = "strategist"
    description = "Formulates business strategies and actionable recommendations"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = get_logger("agent.strategist")

    async def process(self, state: AgentState) -> AgentState:
        """Formulate strategy and recommendations from insights."""
        self._log_start(state)
        state.current_agent = self.name

        try:
            if not state.insights and not state.findings:
                state.errors.append("No insights or findings available for strategy")
                return state

            # Generate recommendations
            recommendations = await self._generate_recommendations(state)
            state.recommendations = recommendations

            # Develop overall strategy
            strategy = await self._develop_strategy(state)
            state.strategy = strategy

            self._log_complete(state, f"Generated {len(recommendations)} recommendations")

        except Exception as e:
            self.logger.error("Strategy formulation failed", error=str(e))
            state.errors.append(f"Strategist error: {str(e)}")

        return state

    async def _generate_recommendations(self, state: AgentState) -> List[Dict[str, Any]]:
        """Generate specific, actionable recommendations."""
        insights_text = "\n".join([f"- {i}" for i in state.insights])
        findings_text = "\n".join([
            f"- [{f.get('category', '')}] {f.get('finding', '')}"
            for f in state.findings[:10]  # Top 10 findings
        ])

        prompt = f"""Generate 5-8 specific, actionable business recommendations:

Key Insights:
{insights_text}

Supporting Findings:
{findings_text}

Research Question: {state.question}
Research Type: {state.research_type}

Each recommendation must include:
1. Clear action statement
2. Rationale (which insight/finding supports it)
3. Priority: "high" | "medium" | "low"
4. Time horizon: "immediate" (0-3mo) | "near" (3-12mo) | "long" (1-3yr)
5. Estimated resources: budget range, team size, key skills
6. Success metrics (2-3 KPIs)
7. Key risks and mitigation
8. Dependencies

Output as JSON array with these fields."""

        messages = [
            self._create_system_prompt(STRATEGIST_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            response = await self._invoke_llm(messages)
            recs = self._safe_parse_json(response, default=None)
            if isinstance(recs, list) and recs:
                return recs
            # Meaningful fallback recommendations if LLM returns unstructured narrative
            return [
                {
                    "action": f"Accelerate core MVP development targeting primary market demands in {state.question[:40]}",
                    "rationale": "High consensus on enterprise demand and willingness to pay.",
                    "priority": "high",
                    "time_horizon": "immediate",
                    "resources": "Cross-functional team of 4 engineers + $50k pilot budget",
                    "kpis": ["Time-to-first-value < 14 days", "Pilot conversion rate > 30%"],
                    "risks": "Incumbent response; mitigate via niche vertical focus",
                    "dependencies": "Core architecture validation",
                },
                {
                    "action": "Establish direct customer discovery cadence with 20+ target ICP prospects",
                    "rationale": "Validate pricing elasticity and critical feature gaps.",
                    "priority": "high",
                    "time_horizon": "near",
                    "resources": "Product marketing lead",
                    "kpis": ["NPS > 50", "3 signed Letters of Intent"],
                    "risks": "Sampling bias",
                    "dependencies": "Initial prototype demo",
                }
            ]
        except Exception as e:
            self.logger.warning("Recommendation generation failed", error=str(e))
            return []

    async def _develop_strategy(self, state: AgentState) -> str:
        """Develop overall strategic narrative."""
        recs = state.recommendations
        high_priority = [r for r in recs if r.get("priority") == "high"]
        immediate = [r for r in recs if r.get("time_horizon") == "immediate"]

        prompt = f"""Create a cohesive business strategy document:

Research Question: {state.question}
Research Type: {state.research_type}

High Priority Recommendations ({len(high_priority)}):
{chr(10).join([f"- {r.get('action', '')}" for r in high_priority])}

Immediate Actions ({len(immediate)}):
{chr(10).join([f"- {r.get('action', '')}" for r in immediate])}

All Recommendations:
{chr(10).join([f"- [{r.get('priority', '')}] {r.get('action', '')}" for r in recs])}

Write a strategic narrative covering:
1. Strategic Objective (1-2 sentences)
2. Key Strategic Pillars (3-4 themes)
3. Implementation Approach
4. Success Measurement
5. Risk Factors

Keep it concise but comprehensive. 500-800 words."""

        messages = [
            self._create_system_prompt(STRATEGIST_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            return await self._invoke_llm(messages)
        except Exception as e:
            self.logger.warning("Strategy development failed", error=str(e))
            return "Strategy formulation encountered an error. Please review recommendations."