from __future__ import annotations

import pytest

from helpdesk.tools import (
    AuthError,
    HelpdeskTools,
    TicketBackend,
    TransientToolError,
    call_with_retry,
)


def test_retry_recovers_after_transient_failures() -> None:
    state = {"calls": 0}

    def flaky() -> str:
        state["calls"] += 1
        if state["calls"] < 3:
            raise TransientToolError("blip")
        return "ok"

    delays: list[float] = []
    assert call_with_retry(flaky, attempts=3, base_delay=0.1, sleep=delays.append) == "ok"
    assert state["calls"] == 3
    assert delays == [0.1, 0.2]  # exponential backoff


def test_retry_gives_up_and_reraises() -> None:
    def always() -> None:
        raise TransientToolError("down")

    delays: list[float] = []
    with pytest.raises(TransientToolError):
        call_with_retry(always, attempts=3, base_delay=0.1, sleep=delays.append)
    assert len(delays) == 2  # no sleep after the final attempt


def test_non_transient_errors_are_not_retried() -> None:
    state = {"calls": 0}

    def denied() -> None:
        state["calls"] += 1
        raise AuthError("nope")

    with pytest.raises(AuthError):
        call_with_retry(denied, attempts=5, sleep=lambda _: None)
    assert state["calls"] == 1


def test_retry_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError):
        call_with_retry(lambda: 1, attempts=0)


def test_create_and_get_ticket_round_trip(tools: HelpdeskTools) -> None:
    created = tools.create_ticket("asha", "VPN keeps dropping", "high")
    assert created["ok"] and created["ticket"]["status"] == "open"
    fetched = tools.get_ticket(created["ticket"]["id"])
    assert fetched["ok"] and fetched["ticket"]["summary"] == "VPN keeps dropping"


def test_get_ticket_not_found(tools: HelpdeskTools) -> None:
    result = tools.get_ticket(999)
    assert result["ok"] is False and result["error"] == "not_found"


@pytest.mark.parametrize(
    ("user", "summary", "priority"),
    [("", "x", "low"), ("u", "  ", "low"), ("u", "x", "urgent")],
)
def test_create_ticket_validates_input(tools: HelpdeskTools, user: str, summary: str, priority: str) -> None:
    result = tools.create_ticket(user, summary, priority)
    assert result["ok"] is False and result["error"] == "invalid_input"


def test_bad_api_key_returns_structured_auth_error_without_retrying(
    kb, backend: TicketBackend, sleeps: list[float]
) -> None:
    tools = HelpdeskTools(kb, backend, "wrong-key", sleep=sleeps.append)
    result = tools.create_ticket("asha", "help", "low")
    assert result["error"] == "auth_failed"
    assert sleeps == []  # auth failures are never retried


def test_missing_api_key_is_rejected(kb, backend: TicketBackend, monkeypatch) -> None:
    monkeypatch.delenv("HELPDESK_API_KEY", raising=False)
    tools = HelpdeskTools(kb, backend, None)
    assert tools.create_ticket("asha", "help")["error"] == "auth_failed"


def test_transient_backend_outage_is_retried_then_succeeds(
    tools: HelpdeskTools, backend: TicketBackend, sleeps: list[float]
) -> None:
    backend.fail_next = 2
    result = tools.create_ticket("asha", "printer jam")
    assert result["ok"] is True
    assert sleeps == [0.2, 0.4]


def test_persistent_outage_surfaces_unavailable(
    tools: HelpdeskTools, backend: TicketBackend
) -> None:
    backend.fail_next = 10
    result = tools.create_ticket("asha", "printer jam")
    assert result["ok"] is False and result["error"] == "unavailable"


def test_search_kb_validation_and_results(tools: HelpdeskTools) -> None:
    assert tools.search_kb("")["error"] == "invalid_input"
    assert tools.search_kb("vpn", k=0)["error"] == "invalid_input"
    ok = tools.search_kb("vpn certificate", k=2)
    assert ok["ok"] and ok["results"][0]["doc"] == "vpn_access.md"


def test_unexpected_exceptions_never_escape(kb, backend: TicketBackend) -> None:
    class Broken:
        def search(self, *args, **kwargs):
            raise RuntimeError("index corrupted")

    tools = HelpdeskTools(Broken(), backend, "test-key")  # type: ignore[arg-type]
    result = tools.search_kb("anything")
    assert result["ok"] is False and result["error"] == "internal_error"
