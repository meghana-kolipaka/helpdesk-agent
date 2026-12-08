"""MCP server exposing the helpdesk tools to any MCP client (Claude Desktop, IDEs, agents).

Run over stdio:

    HELPDESK_API_KEY=secret python -m helpdesk.mcp_server
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from helpdesk.rag import KnowledgeBase
from helpdesk.tools import API_KEY_ENV, HelpdeskTools, TicketBackend

DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"


def create_server(tools: HelpdeskTools) -> FastMCP:
    """Register the helpdesk tools on a FastMCP server."""
    server = FastMCP("helpdesk")

    @server.tool()
    def search_kb(query: str, k: int = 3) -> dict[str, Any]:
        """Search the IT knowledge base and return the most relevant passages."""
        return tools.search_kb(query, k=k)

    @server.tool()
    def create_ticket(user: str, summary: str, priority: str = "medium") -> dict[str, Any]:
        """Create a support ticket. Priority is one of: low, medium, high, critical."""
        return tools.create_ticket(user, summary, priority)

    @server.tool()
    def get_ticket(ticket_id: int) -> dict[str, Any]:
        """Look up a support ticket by its numeric id."""
        return tools.get_ticket(ticket_id)

    return server


def build_default_tools() -> HelpdeskTools:
    api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        raise SystemExit(f"Set {API_KEY_ENV} before starting the MCP server.")
    kb = KnowledgeBase.from_directory(os.environ.get("HELPDESK_KB_DIR", DEFAULT_KB_DIR))
    backend = TicketBackend(api_key, os.environ.get("HELPDESK_DB", "helpdesk.db"))
    return HelpdeskTools(kb, backend, api_key)


def main() -> None:
    create_server(build_default_tools()).run()


if __name__ == "__main__":
    main()
