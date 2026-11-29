"""
Orchestrator Agent - Coordinates the multi-agent research workflow.
"""
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import AgentState, BaseAgent
from app.core.logging import get_logger


ORCHESTRATOR_SYSTEM_PROMPT = """You are the Research Orchestrator responsible for coordinating
a multi-agent market research workflow.

Your role:
1. Plan the research approach based on the question and type
2. Coordinate agent execution sequence
3. Synthesize final report from all agent outputs
4. Manage iterations and quality gates
5. Ensure coherent, comprehensive output

Guidelines:
- Adapt workflow based on research type
- Decide when to iterate vs. conclude
- Balance depth with efficiency
- Ensure all agents contribute meaningfully
- Produce executive summary and final report

Output format: Final research report with executive summary, detailed findings, and recommendations."""


class OrchestratorAgent(BaseAgent):
    """Agent responsible for orchestrating the multi-agent workflow and producing final output."""

    name = "orchestrator"
    description = "Coordinates multi-agent workflow and produces final research report"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = get_logger("agent.orchestrator")

    async def process(self, state: AgentState) -> AgentState:
        """Orchestrate workflow and generate final report."""
        self._log_start(state)
        state.current_agent = self.name

        try:
            # Generate executive summary
            executive_summary = await self._generate_executive_summary(state)
            state.executive_summary = executive_summary

            # Generate final report
            final_report = await self._generate_final_report(state)
            state.final_report = final_report

            self._log_complete(state, "Final report generated")

        except Exception as e:
            self.logger.error("Orchestration failed", error=str(e))
            state.errors.append(f"Orchestrator error: {str(e)}")

        return state

    async def _generate_executive_summary(self, state: AgentState) -> str:
        """Generate concise executive summary."""
        # Compile key information
        findings_summary = "\n".join([
            f"- {f.get('finding', '')} (confidence: {f.get('confidence', 0):.1f})"
            for f in state.findings[:8]
        ])

        insights_text = "\n".join([f"- {i}" for i in state.insights])

        recs_summary = "\n".join([
            f"- [{r.get('priority', '')}] {r.get('action', '')}"
            for r in state.recommendations[:5]
        ])

        validation = f"Validation Score: {state.validation_score:.0%}"

        prompt = f"""Write a concise executive summary (150-250 words) for this research:

Research Question: {state.question}
Research Type: {state.research_type}

Key Findings:
{findings_summary}

Strategic Insights:
{insights_text}

Top Recommendations:
{recs_summary}

{validation}

The summary should:
1. State the research question and approach
2. Highlight 2-3 most important findings
3. Present key strategic insight
4. List top 3 recommendations
5. Note research confidence level

Write for a busy executive - clear, direct, actionable."""

        messages = [
            self._create_system_prompt(ORCHESTRATOR_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            return await self._invoke_llm(messages)
        except Exception as e:
            self.logger.warning("Executive summary generation failed", error=str(e))
            return f"Research completed on: {state.question}. {len(state.findings)} findings generated with {state.validation_score:.0%} validation score."

    async def _generate_final_report(self, state: AgentState) -> str:
        """Generate comprehensive final report."""
        # Build comprehensive report sections
        sections = []

        # 1. Executive Summary
        sections.append(f"# Executive Summary\n\n{state.executive_summary}\n")

        # 2. Research Methodology
        methodology = self._generate_methodology_section(state)
        sections.append(methodology)

        # 3. Detailed Findings
        findings_section = self._generate_findings_section(state)
        sections.append(findings_section)

        # 4. Strategic Insights
        insights_section = self._generate_insights_section(state)
        sections.append(insights_section)

        # 5. Strategy & Recommendations
        strategy_section = self._generate_strategy_section(state)
        sections.append(strategy_section)

        # 6. Validation & Limitations
        validation_section = self._generate_validation_section(state)
        sections.append(validation_section)

        # 7. Sources
        sources_section = self._generate_sources_section(state)
        sections.append(sources_section)

        return "\n\n---\n\n".join(sections)

    def _generate_methodology_section(self, state: AgentState) -> str:
        """Generate methodology section."""
        source_types = {}
        for s in state.sources:
            st = s.get("source_type", "unknown")
            source_types[st] = source_types.get(st, 0) + 1

        return f"""# Research Methodology

**Research Question:** {state.question}
**Research Type:** {state.research_type.replace('_', ' ').title()}
**Context:** {state.context or 'Not specified'}

**Approach:**
Multi-agent research workflow with specialized agents:
1. **Researcher** - Data collection from web, documents, and databases
2. **Analyst** - Data synthesis, pattern recognition, insight generation
3. **Strategist** - Business strategy formulation and recommendation development
4. **Critic** - Quality validation, bias detection, completeness check
5. **Orchestrator** - Workflow coordination and final report synthesis

**Sources Used:** {len(state.sources)} total
""" + "\n".join([f"- {k.title()}: {v}" for k, v in source_types.items()]) + f"""

**Iterations:** {state.iteration}/{state.max_iterations}
**Validation Score:** {state.validation_score:.0%}
"""

    def _generate_findings_section(self, state: AgentState) -> str:
        """Generate detailed findings section."""
        if not state.findings:
            return "# Detailed Findings\n\nNo findings generated."

        # Group by category
        by_category = {}
        for f in state.findings:
            cat = f.get("category", "other").replace('_', ' ').title()
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(f)

        lines = ["# Detailed Findings\n"]

        for category, findings in sorted(by_category.items()):
            lines.append(f"## {category}\n")
            for i, f in enumerate(findings, 1):
                confidence = f.get("confidence", 0)
                conf_label = "High" if confidence > 0.75 else "Medium" if confidence > 0.5 else "Low"
                lines.append(f"### Finding {i}: {f.get('finding', '')}")
                lines.append(f"**Confidence:** {confidence:.0%} ({conf_label})")
                lines.append(f"**Type:** {f.get('type', 'N/A').replace('_', ' ').title()}")

                evidence = f.get("evidence", [])
                if evidence:
                    lines.append("**Evidence:**")
                    for e in evidence[:3]:
                        lines.append(f"- {e}")

                sources = f.get("sources", [])
                if sources:
                    lines.append(f"**Sources:** {', '.join(str(s) for s in sources)}")

                implications = f.get("implications", "")
                if implications:
                    lines.append(f"**Implications:** {implications}")

                lines.append("")

        return "\n".join(lines)

    def _generate_insights_section(self, state: AgentState) -> str:
        """Generate insights section."""
        if not state.insights:
            return "# Strategic Insights\n\nNo insights generated."

        lines = ["# Strategic Insights\n"]
        for i, insight in enumerate(state.insights, 1):
            lines.append(f"{i}. {insight}")
        return "\n".join(lines)

    def _generate_strategy_section(self, state: AgentState) -> str:
        """Generate strategy and recommendations section."""
        lines = ["# Strategy & Recommendations\n"]

        if state.strategy:
            lines.append("## Overall Strategy\n")
            lines.append(state.strategy)
            lines.append("")

        if state.recommendations:
            lines.append("## Recommendations\n")

            # Group by priority
            for priority in ["high", "medium", "low"]:
                pri_recs = [r for r in state.recommendations if r.get("priority") == priority]
                if not pri_recs:
                    continue

                lines.append(f"### {priority.title()} Priority\n")
                for i, r in enumerate(pri_recs, 1):
                    lines.append(f"#### {i}. {r.get('action', '')}")
                    lines.append(f"**Rationale:** {r.get('rationale', 'Not specified')}")
                    lines.append(f"**Time Horizon:** {r.get('time_horizon', 'Not specified').title()}")

                    resources = r.get("resources", {})
                    if resources:
                        lines.append(f"**Resources:** {resources}")

                    metrics = r.get("success_metrics", [])
                    if metrics:
                        lines.append(f"**Success Metrics:** {', '.join(metrics)}")

                    risks = r.get("risks", [])
                    if risks:
                        lines.append(f"**Risks:** {', '.join(risks)}")

                    deps = r.get("dependencies", [])
                    if deps:
                        lines.append(f"**Dependencies:** {', '.join(deps)}")

                    lines.append("")

        return "\n".join(lines)

    def _generate_validation_section(self, state: AgentState) -> str:
        """Generate validation and limitations section."""
        lines = [
            "# Validation & Limitations\n",
            f"## Validation Score: {state.validation_score:.0%}\n",
        ]

        if state.critiques:
            lines.append("## Critique Points\n")
            for c in state.critiques:
                severity = c.get("severity", "medium").upper()
                lines.append(f"- **[{severity}]** {c.get('issue', '')}")
                if c.get("suggestion"):
                    lines.append(f"  - *Suggestion:* {c.get('suggestion')}")
            lines.append("")

        lines.append("## Limitations\n")
        lines.append("- Research based on publicly available sources as of analysis date")
        lines.append("- Source credibility assessed algorithmically; manual verification recommended for critical decisions")
        lines.append("- Market conditions may have changed since data collection")
        lines.append("- Recommendations should be validated with internal stakeholders and domain experts")

        if state.errors:
            lines.append("\n## Errors Encountered\n")
            for err in state.errors:
                lines.append(f"- {err}")

        return "\n".join(lines)

    def _generate_sources_section(self, state: AgentState) -> str:
        """Generate sources appendix."""
        if not state.sources:
            return "# Sources\n\nNo sources cited."

        lines = ["# Sources\n"]
        for i, s in enumerate(state.sources, 1):
            cred = s.get("credibility_score", 0)
            cred_label = "★★★" if cred > 0.8 else "★★" if cred > 0.6 else "★"
            lines.append(f"{i}. **{s.get('title', 'Untitled')}** {cred_label}")
            lines.append(f"   Type: {s.get('source_type', 'Unknown').title()} | Credibility: {cred:.0%}")
            if s.get("url"):
                lines.append(f"   URL: {s.get('url')}")
            if s.get("snippet"):
                lines.append(f"   Excerpt: {s.get('snippet')[:200]}...")
            lines.append("")

        return "\n".join(lines)