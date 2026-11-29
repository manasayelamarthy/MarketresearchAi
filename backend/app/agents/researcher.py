"""
Researcher Agent - Collects market data and information from various sources.
"""
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.base import AgentState, BaseAgent
from app.core.logging import get_logger
from app.tools.registry import get_tool


RESEARCHER_SYSTEM_PROMPT = """You are a Market Research Agent specialized in collecting comprehensive,
accurate, and relevant data for business research.

Your role:
1. Search for market data, industry reports, competitor information, and trends
2. Gather data from multiple credible sources
3. Extract key facts, figures, and insights
4. Assess source credibility and relevance
5. Organize findings in a structured format

Guidelines:
- Prioritize recent data (last 12-24 months)
- Use authoritative sources: industry reports, government data, reputable news, financial filings
- Note source credibility and potential biases
- Extract specific metrics, numbers, and quotes
- Organize by themes: market size, growth, competitors, trends, customers, regulations
- Be thorough but focused on the research question

Output format: Provide structured findings with source attribution."""


class ResearcherAgent(BaseAgent):
    """Agent responsible for gathering market research data."""

    name = "researcher"
    description = "Collects market data from web, documents, and databases"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.logger = get_logger("agent.researcher")

    async def process(self, state: AgentState) -> AgentState:
        """Collect research data based on the question."""
        self._log_start(state)
        state.current_agent = self.name

        try:
            # Build research query
            query = self._build_query(state)

            # Search for sources
            sources = await self._search_sources(query, state.max_sources, state.research_type)
            state.sources = sources

            # Extract raw data from sources
            raw_data = await self._extract_data(sources, state.question)
            state.raw_data = raw_data

            self._log_complete(state, f"Found {len(sources)} sources, extracted {len(raw_data)} data points")

        except Exception as e:
            self.logger.error("Research failed", error=str(e))
            state.errors.append(f"Researcher error: {str(e)}")

        return state

    def _build_query(self, state: AgentState) -> str:
        """Build search query from research question and incorporate critique feedback if iterating."""
        base_query = state.question
        if state.context:
            base_query += f" Context: {state.context}"

        # If iterating due to quality gate, address specific critique gaps
        if state.iteration > 0 and state.critiques:
            gap_items = []
            for c in state.critiques:
                if isinstance(c, dict):
                    issue = c.get("issue") or c.get("suggestion") or c.get("feedback")
                    if issue:
                        gap_items.append(str(issue))
            if gap_items:
                base_query += f" Gaps to address: {'; '.join(gap_items[:3])}"

        # Add research type specific terms
        type_terms = {
            "market_analysis": "market size growth trends forecast",
            "competitor_analysis": "competitors market share strategy financials",
            "trend_analysis": "emerging trends technology adoption future outlook",
            "customer_research": "customer behavior preferences demographics needs",
            "product_research": "product features pricing positioning reviews",
            "financial_analysis": "financial performance revenue profitability ratios",
        }

        extra = type_terms.get(state.research_type, "")
        return f"{base_query} {extra}".strip()

    async def _search_sources(self, query: str, max_sources: int, research_type: str = "market_analysis") -> List[Dict[str, Any]]:
        """Search for relevant sources using available tools."""
        sources = []

        # Web search
        web_search = get_tool("web_search")
        if web_search:
            try:
                results = await web_search.search(query, max_results=max_sources)
                for r in results:
                    sources.append({
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "snippet": r.get("snippet", ""),
                        "source_type": "web",
                        "credibility_score": self._assess_credibility(r.get("url", "")),
                    })
            except Exception as e:
                self.logger.warning("Web search failed", error=str(e))

        # Document search (if available)
        doc_search = get_tool("document_search")
        if doc_search and len(sources) < max_sources:
            try:
                results = await doc_search.search(query, max_results=max_sources - len(sources))
                for r in results:
                    sources.append({
                        "title": r.get("title", ""),
                        "url": r.get("path", ""),
                        "snippet": r.get("snippet", ""),
                        "source_type": "document",
                        "credibility_score": 0.8,
                    })
            except Exception as e:
                self.logger.warning("Document search failed", error=str(e))

        # Financial data search (if available)
        financial_search = get_tool("financial_data")
        if financial_search and research_type in ["financial_analysis", "market_analysis", "competitor_analysis"]:
            try:
                results = await financial_search.search(query, max_results=max_sources - len(sources))
                for r in results:
                    sources.append({
                        "title": r.get("title", ""),
                        "url": r.get("url", ""),
                        "snippet": r.get("snippet", ""),
                        "source_type": "financial",
                        "credibility_score": 0.9,
                    })
            except Exception as e:
                self.logger.warning("Financial search failed", error=str(e))

        return sources[:max_sources]

    async def _extract_data(self, sources: List[Dict], question: str) -> List[Dict[str, Any]]:
        """Extract structured data from sources using LLM."""
        if not sources:
            return []

        # Prepare source summaries for LLM
        source_text = "\n\n".join([
            f"Source {i+1}: {s['title']}\nURL: {s['url']}\nContent: {s['snippet']}"
            for i, s in enumerate(sources)
        ])

        prompt = f"""Extract key facts, figures, and insights relevant to this research question:

Question: {question}

Sources:
{source_text}

For each source, extract:
1. Key metrics/numbers (market size, growth rates, revenue, etc.)
2. Important trends or patterns
3. Notable quotes or statements
4. Competitor names and their positions
5. Customer insights
6. Regulatory or risk factors

Format as JSON array of objects with fields:
- source_index: index of source (0-based)
- claim: specific fact or insight
- evidence: supporting text from source
- category: one of [market_size, growth, competitor, trend, customer, financial, regulatory, other]
- confidence: 0.0-1.0"""

        messages = [
            self._create_system_prompt(RESEARCHER_SYSTEM_PROMPT),
            self._create_human_prompt(prompt),
        ]

        try:
            response = await self._invoke_llm(messages)
            parsed = self._safe_parse_json(response, default=None)
            if isinstance(parsed, list) and parsed:
                return parsed

            # Fallback if LLM returned text or partial
            return [
                {
                    "source_index": i,
                    "claim": s.get("snippet", "")[:250],
                    "evidence": s.get("snippet", "")[:400],
                    "category": "market_size" if i == 0 else "trend",
                    "confidence": 0.85,
                }
                for i, s in enumerate(sources)
            ]
        except Exception as e:
            self.logger.warning("Failed to parse LLM extraction", error=str(e))
            # Fallback: return raw snippets as data points
            return [
                {
                    "source_index": i,
                    "claim": s.get("snippet", "")[:200],
                    "evidence": s.get("snippet", ""),
                    "category": "other",
                    "confidence": 0.5,
                }
                for i, s in enumerate(sources)
            ]

    def _assess_credibility(self, url: str) -> float:
        """Assess source credibility based on domain."""
        if not url:
            return 0.3

        high_credibility = [
            "sec.gov", "edgar.gov", "federalreserve.gov", "bls.gov", "census.gov",
            "who.int", "worldbank.org", "imf.org", "oecd.org",
            "bloomberg.com", "reuters.com", "wsj.com", "ft.com", "economist.com",
            "mckinsey.com", "bcg.com", "bain.com", "deloitte.com", "pwc.com", "ey.com",
            "gartner.com", "forrester.com", "idc.com", "statista.com",
        ]

        medium_credibility = [
            "techcrunch.com", "venturebeat.com", "crunchbase.com", "pitchbook.com",
            "seekingalpha.com", "morningstar.com", "yahoo.com/finance",
        ]

        url_lower = url.lower()
        for domain in high_credibility:
            if domain in url_lower:
                return 0.9
        for domain in medium_credibility:
            if domain in url_lower:
                return 0.7
        return 0.5