"""
Critic Agent - Validates research quality, checks for biases, and ensures rigor.
"""
from typing import Any, Dict, List

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import AgentState, BaseAgent
from app.core.logging import get_logger


CRITIC_SYSTEM_PROMPT = """You are a Research Quality Critic specialized in validating
market research for accuracy, completeness, and bias.

Your role:
1. Assess research methodology and source quality
2. Identify potential biases (confirmation, selection, recency, authority)
3. Check for logical fallacies and unsupported claims
4. Verify evidence chains and source attribution
5. Evaluate completeness and gaps
6. Score overall research quality

Guidelines:
- Be rigorous but constructive
- Identify specific issues with evidence
- Distinguish between major flaws and minor limitations
- Consider the research type and scope
- Check for: cherry-picking, overgeneralization, correlation vs causation
- Assess source diversity and credibility balance
- Validate quantitative claims have supporting data
- Ensure recommendations are grounded in findings

Output format: Structured critique with specific issues, scores, and improvement suggestions."""


class CriticAgent(BaseAgent):
    """Agent responsible for validating research quality and identifying issues."""

    name = "critic"
    description = "Validates research quality, checks for biases and gaps"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = get_logger("agent.critic")

    async def process(self, state: AgentState) -> AgentState:
        """Critique the research and assign validation score."""
        self._log_start(state)
        state.current_agent = self.name

        try:
            # Run critique checks
            critiques = await self._run_critiques(state)
            state.critiques = critiques

            # Calculate overall validation score
            validation_score = self._calculate_score(critiques)
            state.validation_score = validation_score

            self._log_complete(state, f"Validation score: {validation_score:.2f}, {len(critiques)} critique points")

        except Exception as e:
            self.logger.error("Critique failed", error=str(e))
            state.errors.append(f"Critic error: {str(e)}")

        return state

    async def _run_critiques(self, state: AgentState) -> List[Dict[str, Any]]:
        """Run all critique checks."""
        critiques = []

        # 1. Source quality assessment
        source_critiques = await self._check_source_quality(state)
        critiques.extend(source_critiques)

        # 2. Evidence chain validation
        evidence_critiques = await self._check_evidence_chains(state)
        critiques.extend(evidence_critiques)

        # 3. Bias detection
        bias_critiques = await self._check_biases(state)
        critiques.extend(bias_critiques)

        # 4. Completeness check
        completeness_critiques = await self._check_completeness(state)
        critiques.extend(completeness_critiques)

        # 5. Recommendation grounding
        rec_critiques = await self._check_recommendation_grounding(state)
        critiques.extend(rec_critiques)

        return critiques

    async def _check_source_quality(self, state: AgentState) -> List[Dict[str, Any]]:
        """Assess source quality and diversity."""
        critiques = []

        if not state.sources:
            critiques.append({
                "type": "source_quality",
                "severity": "high",
                "issue": "No sources cited",
                "suggestion": "Add credible sources to support findings",
            })
            return critiques

        # Check source count
        if len(state.sources) < 3:
            critiques.append({
                "type": "source_quality",
                "severity": "medium",
                "issue": f"Only {len(state.sources)} sources (minimum 3 recommended)",
                "suggestion": "Expand source base for better coverage",
            })

        # Check credibility scores
        cred_scores = [s.get("credibility_score", 0.5) for s in state.sources]
        avg_cred = sum(cred_scores) / len(cred_scores) if cred_scores else 0

        if avg_cred < 0.6:
            critiques.append({
                "type": "source_quality",
                "severity": "high",
                "issue": f"Low average source credibility: {avg_cred:.1f}",
                "suggestion": "Prioritize authoritative sources (government, industry reports, reputable news)",
            })
        elif avg_cred < 0.75:
            critiques.append({
                "type": "source_quality",
                "severity": "medium",
                "issue": f"Moderate source credibility: {avg_cred:.1f}",
                "suggestion": "Add more high-credibility sources",
            })

        # Check source diversity
        source_types = set(s.get("source_type", "unknown") for s in state.sources)
        if len(source_types) < 2:
            critiques.append({
                "type": "source_quality",
                "severity": "medium",
                "issue": f"Limited source diversity: only {source_types}",
                "suggestion": "Include multiple source types (web, documents, financial, academic)",
            })

        # Check recency (would need date metadata)
        # This is a placeholder for date-based checks

        return critiques

    async def _check_evidence_chains(self, state: AgentState) -> List[Dict[str, Any]]:
        """Validate that findings have proper evidence."""
        critiques = []

        for finding in state.findings:
            confidence = finding.get("confidence", 0)
            sources = finding.get("sources", [])
            evidence = finding.get("evidence", [])

            if confidence > 0.8 and len(sources) < 2:
                critiques.append({
                    "type": "evidence_chain",
                    "severity": "medium",
                    "issue": f"High confidence finding ({confidence:.1f}) but only {len(sources)} source(s)",
                    "finding": finding.get("finding", ""),
                    "suggestion": "Add corroborating sources for high-confidence claims",
                })

            if not evidence:
                critiques.append({
                    "type": "evidence_chain",
                    "severity": "high",
                    "issue": "Finding lacks evidence",
                    "finding": finding.get("finding", ""),
                    "suggestion": "Link each finding to specific source evidence",
                })

            # Check for quantified claims without data
            finding_text = finding.get("finding", "").lower()
            if any(word in finding_text for word in ["%", "percent", "growth", "increase", "decrease", "market size", "revenue", "share"]):
                has_numbers = any(any(c.isdigit() for c in e) for e in evidence)
                if not has_numbers:
                    critiques.append({
                        "type": "evidence_chain",
                        "severity": "medium",
                        "issue": "Quantitative claim without numeric evidence",
                        "finding": finding.get("finding", ""),
                        "suggestion": "Provide specific numbers, percentages, or ranges",
                    })

        return critiques

    async def _check_biases(self, state: AgentState) -> List[Dict[str, Any]]:
        """Check for common research biases."""
        critiques = []

        # Confirmation bias: check if findings only support one direction
        positive_findings = sum(1 for f in state.findings if "growth" in f.get("finding", "").lower() or "increase" in f.get("finding", "").lower() or "opportunity" in f.get("finding", "").lower())
        negative_findings = sum(1 for f in state.findings if "decline" in f.get("finding", "").lower() or "decrease" in f.get("finding", "").lower() or "risk" in f.get("finding", "").lower() or "threat" in f.get("finding", "").lower())

        if positive_findings > 0 and negative_findings == 0:
            critiques.append({
                "type": "bias",
                "severity": "medium",
                "issue": "Potential confirmation bias - only positive findings identified",
                "suggestion": "Actively search for risks, challenges, and negative signals",
            })
        elif negative_findings > 0 and positive_findings == 0:
            critiques.append({
                "type": "bias",
                "severity": "medium",
                "issue": "Potential negativity bias - only risks/challenges identified",
                "suggestion": "Also identify opportunities and positive indicators",
            })

        # Authority bias: over-reliance on high-profile sources
        high_auth_sources = sum(1 for s in state.sources if s.get("credibility_score", 0) > 0.85)
        if high_auth_sources > len(state.sources) * 0.7:
            critiques.append({
                "type": "bias",
                "severity": "low",
                "issue": "High reliance on authority sources",
                "suggestion": "Include diverse perspectives including niche experts and primary data",
            })

        # Recency bias check (placeholder)

        return critiques

    async def _check_completeness(self, state: AgentState) -> List[Dict[str, Any]]:
        """Check if research covers expected areas for the research type."""
        critiques = []

        expected_categories = {
            "market_analysis": ["market_size", "growth", "trend", "customer", "competitor"],
            "competitor_analysis": ["competitor", "financial", "trend", "market_size"],
            "trend_analysis": ["trend", "customer", "technology", "regulatory"],
            "customer_research": ["customer", "trend", "competitor"],
            "product_research": ["product", "customer", "competitor", "financial"],
            "financial_analysis": ["financial", "competitor", "market_size", "growth"],
        }

        expected = expected_categories.get(state.research_type, [])
        found_categories = set(f.get("category", "") for f in state.findings)

        missing = [c for c in expected if c not in found_categories]
        if missing:
            critiques.append({
                "type": "completeness",
                "severity": "medium",
                "issue": f"Missing expected categories for {state.research_type}: {missing}",
                "suggestion": f"Research should cover: {', '.join(expected)}",
            })

        # Check if recommendations address all high-priority findings
        if state.recommendations:
            rec_categories = set()
            for r in state.recommendations:
                rationale = r.get("rationale", "").lower()
                for cat in expected:
                    if cat in rationale:
                        rec_categories.add(cat)

            uncovered = [c for c in expected if c not in rec_categories]
            if uncovered:
                critiques.append({
                    "type": "completeness",
                    "severity": "low",
                    "issue": f"Recommendations don't address: {uncovered}",
                    "suggestion": "Ensure recommendations cover all key finding areas",
                })

        return critiques

    async def _check_recommendation_grounding(self, state: AgentState) -> List[Dict[str, Any]]:
        """Verify recommendations are grounded in findings."""
        critiques = []

        for rec in state.recommendations:
            rationale = rec.get("rationale", "")
            if not rationale:
                critiques.append({
                    "type": "recommendation_grounding",
                    "severity": "high",
                    "issue": "Recommendation lacks rationale",
                    "recommendation": rec.get("action", ""),
                    "suggestion": "Link each recommendation to specific findings/insights",
                })
            elif len(rationale) < 20:
                critiques.append({
                    "type": "recommendation_grounding",
                    "severity": "medium",
                    "issue": "Recommendation rationale too brief",
                    "recommendation": rec.get("action", ""),
                    "suggestion": "Provide detailed reasoning linking to evidence",
                })

        return critiques

    def _calculate_score(self, critiques: List[Dict[str, Any]]) -> float:
        """Calculate overall validation score from critiques."""
        if not critiques:
            return 1.0

        # Weight by severity
        severity_weights = {"high": 0.20, "medium": 0.10, "low": 0.05}
        total_deduction = sum(severity_weights.get(c.get("severity", "medium"), 0.10) for c in critiques)

        # Cap at 1.0, floor at 0.10 so it remains positive
        score = max(0.10, min(1.0, 1.0 - total_deduction))
        return round(score, 2)