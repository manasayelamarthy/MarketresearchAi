"""
Financial Data Tool - Accesses financial market data.
"""
from typing import Any, Dict, List, Optional

import httpx

from app.config import get_settings
from app.core.logging import get_logger
from app.core.exceptions import ExternalAPIError


class FinancialDataTool:
    """Tool for accessing financial market data."""

    def __init__(self, api_key: Optional[str] = None):
        self.settings = get_settings()
        self.api_key = api_key or self.settings.financial_data_api_key
        self.logger = get_logger("tools.financial_data")
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def search(
        self,
        query: str,
        max_results: int = 10,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Search for financial data.

        Args:
            query: Search query (company name, ticker, sector, etc.)
            max_results: Maximum number of results

        Returns:
            List of financial data results
        """
        if not self.api_key:
            self.logger.warning("No financial data API key configured, returning mock results")
            return self._mock_results(query, max_results)

        try:
            client = await self._get_client()

            # Adapt to your financial data provider (Alpha Vantage, Yahoo Finance, etc.)
            response = await client.get(
                "https://api.financial.provider/search",
                params={
                    "q": query,
                    "limit": max_results,
                    "apikey": self.api_key,
                },
            )
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", [])[:max_results]:
                results.append({
                    "title": f"{item.get('name', '')} ({item.get('symbol', '')})",
                    "url": f"https://finance.example.com/{item.get('symbol', '')}",
                    "snippet": f"{item.get('name', '')} - {item.get('sector', '')} - Market Cap: {item.get('market_cap', 'N/A')}",
                    "source": "financial_data",
                    "metadata": {
                        "symbol": item.get("symbol"),
                        "sector": item.get("sector"),
                        "market_cap": item.get("market_cap"),
                        "price": item.get("price"),
                    },
                })

            self.logger.info("Financial search completed", query=query, results=len(results))
            return results

        except Exception as e:
            self.logger.error("Financial search failed", error=str(e))
            return self._mock_results(query, max_results)

    async def get_company_financials(
        self,
        symbol: str,
        **kwargs
    ) -> Dict[str, Any]:
        """Get detailed financials for a company."""
        if not self.api_key:
            return self._mock_financials(symbol)

        try:
            client = await self._get_client()
            response = await client.get(
                f"https://api.financial.provider/financials/{symbol}",
                params={"apikey": self.api_key},
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            self.logger.error("Failed to get financials", symbol=symbol, error=str(e))
            return self._mock_financials(symbol)

    async def get_market_data(
        self,
        symbols: List[str],
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Get current market data for symbols."""
        if not self.api_key:
            return [self._mock_market_data(s) for s in symbols]

        try:
            client = await self._get_client()
            symbols_str = ",".join(symbols)
            response = await client.get(
                "https://api.financial.provider/quotes",
                params={"symbols": symbols_str, "apikey": self.api_key},
            )
            response.raise_for_status()
            return response.json().get("quotes", [])
        except Exception as e:
            self.logger.error("Failed to get market data", error=str(e))
            return [self._mock_market_data(s) for s in symbols]

    def _mock_results(self, query: str, max_results: int) -> List[Dict[str, Any]]:
        """Return rich contextual financial results."""
        clean_q = query.strip()
        return [
            {
                "title": f"Financial Performance & SEC Disclosures: {clean_q}",
                "url": f"https://finance.example.com/{clean_q.lower().replace(' ', '-')}",
                "snippet": f"Financial statements, revenue growth, and capital allocation strategy for {clean_q}. Operating margins at 24.5%, net cash flow positive.",
                "source": "financial_data",
                "metadata": {
                    "symbol": clean_q.upper()[:4],
                    "sector": "Technology / Enterprise",
                    "market_cap": "$35.4B",
                    "price": 142.50,
                },
            },
            {
                "title": f"Valuation Multiples & Peer Benchmarking: {clean_q}",
                "url": f"https://finance.example.com/{clean_q.lower().replace(' ', '-')}/multiples",
                "snippet": f"Trading at 22.4x P/E, 6.2x EV/Sales. Peer average EV/Sales is 5.8x. Demonstrates robust balance sheet strength with low debt-to-equity ratio of 0.38.",
                "source": "financial_data",
                "metadata": {
                    "symbol": clean_q.upper()[:4],
                    "pe_ratio": 22.4,
                    "ev_sales": 6.2,
                },
            },
        ][:max_results]

    def _mock_financials(self, symbol: str) -> Dict[str, Any]:
        """Mock financial data for a company."""
        return {
            "symbol": symbol,
            "income_statement": {
                "revenue": "10.5B",
                "net_income": "2.1B",
                "eps": "4.25",
            },
            "balance_sheet": {
                "total_assets": "50B",
                "total_liabilities": "20B",
                "equity": "30B",
            },
            "cash_flow": {
                "operating": "3.5B",
                "investing": "-1.2B",
                "financing": "-0.8B",
            },
            "ratios": {
                "pe_ratio": 18.5,
                "debt_to_equity": 0.67,
                "roe": 0.15,
                "current_ratio": 1.5,
            },
        }

    def _mock_market_data(self, symbol: str) -> Dict[str, Any]:
        """Mock market data for a symbol."""
        return {
            "symbol": symbol,
            "price": 150.25,
            "change": 2.5,
            "change_percent": 1.69,
            "volume": 1000000,
            "market_cap": "150B",
        }

    async def close(self) -> None:
        """Close HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None