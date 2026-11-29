"""Tools package - External tool integrations for agents."""
from app.tools.registry import ToolRegistry, get_tool, register_tool, initialize_default_tools
from app.tools.web_search import WebSearchTool
from app.tools.document_loader import DocumentLoaderTool
from app.tools.financial_data import FinancialDataTool

# Auto-initialize default tools on import
initialize_default_tools()

__all__ = [
    "ToolRegistry",
    "get_tool",
    "register_tool",
    "initialize_default_tools",
    "WebSearchTool",
    "DocumentLoaderTool",
    "FinancialDataTool",
]
