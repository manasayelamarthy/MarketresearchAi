"""
Tool Registry - Central registry for all agent tools.
"""
from typing import Any, Dict, List, Optional

from app.core.logging import get_logger


class ToolRegistry:
    """Registry for managing and accessing tools."""

    _instance: Optional["ToolRegistry"] = None
    _tools: Dict[str, Any] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._tools = {}
        return cls._instance

    def register(self, name: str, tool: Any) -> None:
        """Register a tool."""
        self._tools[name] = tool
        get_logger("tools.registry").info("Tool registered", name=name)

    def get(self, name: str) -> Optional[Any]:
        """Get a tool by name."""
        return self._tools.get(name)

    def list_tools(self) -> List[str]:
        """List all registered tool names."""
        return list(self._tools.keys())

    def clear(self) -> None:
        """Clear all tools."""
        self._tools.clear()


# Global registry instance
_registry = ToolRegistry()


def get_tool(name: str) -> Optional[Any]:
    """Get a tool from the global registry."""
    return _registry.get(name)


def register_tool(name: str, tool: Any) -> None:
    """Register a tool in the global registry."""
    _registry.register(name, tool)


def list_tools() -> List[str]:
    """List all registered tools."""
    return _registry.list_tools()


def initialize_default_tools(rag_service: Optional[Any] = None) -> None:
    """Initialize and register default tools."""
    from app.tools.web_search import WebSearchTool
    from app.tools.financial_data import FinancialDataTool
    from app.tools.document_loader import DocumentLoaderTool

    register_tool("web_search", WebSearchTool())
    register_tool("financial_data", FinancialDataTool())
    doc_tool = DocumentLoaderTool()
    register_tool("document_search", doc_tool)
    register_tool("document_loader", doc_tool)

    if rag_service:
        register_tool("rag_search", rag_service)
