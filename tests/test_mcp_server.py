from __future__ import annotations

import asyncio
import json
from typing import Any

from helpdesk.mcp_server import create_server
from helpdesk.tools import HelpdeskTools


def _call(server, name: str, args: dict[str, Any]) -> dict[str, Any]:
    result = asyncio.run(server.call_tool(name, args))
    content = result[0] if isinstance(result, tuple) else result
    return json.loads(content[0].text)


def test_server_registers_the_three_tools(tools: HelpdeskTools) -> None:
    names = {t.name for t in asyncio.run(create_server(tools).list_tools())}
    assert names == {"search_kb", "create_ticket", "get_ticket"}


def test_tools_have_descriptions_for_clients(tools: HelpdeskTools) -> None:
    listed = asyncio.run(create_server(tools).list_tools())
    assert all(t.description for t in listed)


def test_search_over_mcp(tools: HelpdeskTools) -> None:
    out = _call(create_server(tools), "search_kb", {"query": "vpn certificate expired", "k": 2})
    assert out["ok"] and out["results"][0]["doc"] == "vpn_access.md"


def test_ticket_flow_over_mcp(tools: HelpdeskTools) -> None:
    server = create_server(tools)
    created = _call(server, "create_ticket", {"user": "asha", "summary": "No audio", "priority": "low"})
    assert created["ok"]
    fetched = _call(server, "get_ticket", {"ticket_id": created["ticket"]["id"]})
    assert fetched["ticket"]["summary"] == "No audio"


def test_validation_errors_are_structured_over_mcp(tools: HelpdeskTools) -> None:
    out = _call(create_server(tools), "create_ticket", {"user": "asha", "summary": "x", "priority": "asap"})
    assert out["ok"] is False and out["error"] == "invalid_input"
