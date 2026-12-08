"""End-to-end check: launch the server as a subprocess and talk real MCP over stdio."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent


async def _session_roundtrip(tmp_path: Path) -> tuple[set[str], dict, dict]:
    env = {**os.environ, "HELPDESK_API_KEY": "stdio-key", "HELPDESK_DB": str(tmp_path / "t.db"),
           "PYTHONPATH": str(ROOT)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "helpdesk.mcp_server"],
                                   env=env, cwd=str(ROOT))
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            names = {t.name for t in (await session.list_tools()).tools}
            search = await session.call_tool("search_kb", {"query": "reset my password"})
            ticket = await session.call_tool(
                "create_ticket", {"user": "asha", "summary": "stdio test", "priority": "low"})
            return names, json.loads(search.content[0].text), json.loads(ticket.content[0].text)


def test_server_works_over_real_stdio_transport(tmp_path: Path) -> None:
    names, search, ticket = asyncio.run(asyncio.wait_for(_session_roundtrip(tmp_path), 30))
    assert names == {"search_kb", "create_ticket", "get_ticket"}
    assert search["results"][0]["doc"] == "password_reset.md"
    assert ticket["ok"] and ticket["ticket"]["id"] == 1


def test_server_refuses_to_start_without_api_key(tmp_path: Path) -> None:
    import subprocess

    env = {k: v for k, v in os.environ.items() if k != "HELPDESK_API_KEY"}
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run([sys.executable, "-m", "helpdesk.mcp_server"], env=env, cwd=str(ROOT),
                          capture_output=True, text=True, timeout=30, input="")
    assert proc.returncode != 0 and "HELPDESK_API_KEY" in (proc.stderr + proc.stdout)
