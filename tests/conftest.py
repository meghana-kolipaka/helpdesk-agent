from __future__ import annotations

import pytest

from helpdesk.mcp_server import DEFAULT_KB_DIR
from helpdesk.rag import KnowledgeBase
from helpdesk.tools import HelpdeskTools, TicketBackend

API_KEY = "test-key"


@pytest.fixture(scope="session")
def kb() -> KnowledgeBase:
    return KnowledgeBase.from_directory(DEFAULT_KB_DIR)


@pytest.fixture()
def backend() -> TicketBackend:
    return TicketBackend(API_KEY)


@pytest.fixture()
def sleeps() -> list[float]:
    return []


@pytest.fixture()
def tools(kb: KnowledgeBase, backend: TicketBackend, sleeps: list[float]) -> HelpdeskTools:
    # Inject a recording sleep so retry tests are instant and can assert the backoff.
    return HelpdeskTools(kb, backend, API_KEY, attempts=3, base_delay=0.2, sleep=sleeps.append)
