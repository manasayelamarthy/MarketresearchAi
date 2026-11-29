"""
LLM Factory - Creates and configures LLM instances.
Supports multiple providers through a unified interface.
"""
from enum import Enum
import os
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from app.config import get_settings


class LLMProvider(str, Enum):
    """Supported LLM providers."""
    FREE_LLM_API = "freellmapi"
    OPENAI = "openai"
    AZURE = "azure"
    ANTHROPIC = "anthropic"
    LOCAL = "local"
    MOCK = "mock"
    GEMINI = "gemini"
    GOOGLE = "google"


class MockChatModel(BaseChatModel):
    """Fast, deterministic mock chat model for unit testing and offline development."""

    def _mock_response(self, prompt: str) -> str:
        lower_p = prompt.lower()
        if "extract key facts" in lower_p or "source_index" in lower_p:
            return """[
  {
    "source_index": 0,
    "claim": "The market demonstrates strong 22.4% compound annual growth.",
    "evidence": "Recent industry benchmarks confirm accelerating enterprise adoption rates.",
    "category": "market_size",
    "confidence": 0.90
  },
  {
    "source_index": 1,
    "claim": "Top competitors are transitioning toward usage-based subscription pricing.",
    "evidence": "Tier 1 vendor disclosures highlight shifts toward consumption monetization.",
    "category": "competitor",
    "confidence": 0.85
  }
]"""
        if "analyze these" in lower_p and "findings" in lower_p:
            return """[
  {
    "category": "market_size",
    "finding": "High consensus on rapid TAM expansion with strong commercial viability.",
    "evidence": ["Multi-source validation confirms sustained annual expansion."],
    "sources": [0, 1],
    "confidence": 0.90,
    "type": "consensus",
    "implications": "Substantial room for specialized differentiated entrants."
  }
]"""
        if "recommendations" in lower_p:
            return """[
  {
    "action": "Deploy specialized MVP with native compliance auditing to win early adopters",
    "rationale": "Directly tackles enterprise buyer pain points while avoiding broad incumbent competition.",
    "priority": "high",
    "time_horizon": "immediate",
    "resources": "Core agile engineering squad & compliance specialist",
    "kpis": ["Sub-14 day client onboarding", "Pilot conversion > 35%"],
    "risks": "Sales cycle duration; mitigate via standardized POC contracts",
    "dependencies": "Security architecture sign-off"
  }
]"""
        if "compare these options" in lower_p:
            return """{
  "comparisons": [
    {
      "option": "Option 1",
      "weighted_score": 86,
      "strengths": ["Rapid time-to-market", "Lower upfront capital exposure"],
      "weaknesses": ["Requires agile execution discipline"]
    }
  ],
  "ranking": ["Option 1"],
  "key_tradeoffs": ["Immediate speed vs long-term contract lock-in"]
}"""
        if "executive summary" in lower_p:
            return "The market assessment reveals strong commercial momentum and substantial addressable demand."
        return "Comprehensive analysis indicates strong commercial viability and competitive defensibility."

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        from langchain_core.messages import AIMessage
        if isinstance(input, str):
            last_prompt = input
        elif hasattr(input, "__iter__") and input:
            last_prompt = getattr(input[-1], "content", str(input[-1]))
        else:
            last_prompt = str(input)
        return AIMessage(content=self._mock_response(last_prompt))

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        return self.invoke(input, config=config, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult
        from langchain_core.messages import AIMessage
        last_prompt = messages[-1].content if messages else ""
        content = self._mock_response(last_prompt)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    @property
    def _llm_type(self) -> str:
        return "mock"


class LLMFactory:
    """Factory for creating LLM instances."""

    _instances: dict[str, BaseChatModel] = {}

    @classmethod
    def create(
        cls,
        provider: Optional[LLMProvider] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ) -> BaseChatModel:
        """
        Create an LLM instance based on provider.
        """
        settings = get_settings()

        # Check for testing or mock mode first
        if (
            os.environ.get("TESTING") == "true"
            or provider == LLMProvider.MOCK
            or settings.llm_provider.lower() == "mock"
        ):
            return MockChatModel()

        # Use settings as defaults
        provider = provider or LLMProvider(settings.llm_provider.lower())
        model = model or settings.llm_model
        temperature = temperature if temperature is not None else settings.llm_temperature
        max_tokens = max_tokens or settings.llm_max_tokens

        # Create cache key
        cache_key = f"{provider.value}:{model}:{temperature}:{max_tokens}"

        if cache_key in cls._instances:
            return cls._instances[cache_key]

        llm = cls._create_llm(
            provider=provider,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            **kwargs,
        )

        cls._instances[cache_key] = llm
        return llm

    @classmethod
    def _create_llm(
        cls,
        provider: LLMProvider,
        model: str,
        temperature: float,
        max_tokens: int,
        api_key: str,
        base_url: str,
        **kwargs: Any,
    ) -> BaseChatModel:
        """Create LLM instance for specific provider."""

        if os.environ.get("TESTING") == "true" or provider == LLMProvider.MOCK:
            return MockChatModel()

        if provider == LLMProvider.FREE_LLM_API:
            return ChatOpenAI(
                model=model,
                base_url=base_url,
                api_key=api_key or "dummy",  # FreeLLMAPI may not need real key
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=kwargs.get("timeout", 5.0),
                max_retries=kwargs.get("max_retries", 1),
                **kwargs,
            )

        elif provider == LLMProvider.OPENAI:
            return ChatOpenAI(
                model=model,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=kwargs.get("timeout", 5.0),
                max_retries=kwargs.get("max_retries", 1),
                **kwargs,
            )

        elif provider == LLMProvider.AZURE:
            return ChatOpenAI(
                model=model,
                api_key=api_key,
                azure_endpoint=base_url,
                api_version=kwargs.get("api_version", "2024-02-15-preview"),
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

        elif provider in (LLMProvider.GEMINI, LLMProvider.GOOGLE):
            gemini_base = "https://generativelanguage.googleapis.com/v1beta/openai/"
            target_base = base_url if (base_url and "localhost" not in base_url and "generativelanguage" in base_url) else gemini_base
            return ChatOpenAI(
                model=model or "gemini-1.5-flash",
                base_url=target_base,
                api_key=api_key,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=kwargs.get("timeout", 45.0),
                max_retries=kwargs.get("max_retries", 2),
                **kwargs,
            )

        elif provider == LLMProvider.LOCAL:
            # For local models via Ollama or similar
            return ChatOpenAI(
                model=model,
                base_url=base_url or "http://localhost:11434/v1",
                api_key=api_key or "ollama",
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    @classmethod
    def clear_cache(cls) -> None:
        """Clear cached LLM instances."""
        cls._instances.clear()


# Convenience function for backward compatibility
def get_llm(
    provider: Optional[LLMProvider] = None,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Get an LLM instance using the factory."""
    return LLMFactory.create(
        provider=provider,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )