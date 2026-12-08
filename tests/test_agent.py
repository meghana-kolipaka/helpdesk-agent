from __future__ import annotations

import pytest

from helpdesk.agent import build_graph, classify_intent
from helpdesk.tools import HelpdeskTools, TicketBackend, TransientToolError


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("I forgot my password", "password_reset"),
        ("vpn will not connect", "vpn"),
        ("the wifi is slow", "network"),
        ("my mailbox is full", "email"),
        ("please install docker", "software"),
        ("I need a new laptop", "hardware"),
        ("my laptop battery is swollen", "hardware_fault"),
        ("I got a phishing email", "security_incident"),
        ("what is for lunch", "other"),
    ],
)
def test_classify_intent(question: str, intent: str) -> None:
    assert classify_intent(question) == intent


def test_risky_intent_wins_over_generic_keywords() -> None:
    # Mentions "email" and "password" but the phishing signal must take priority.
    assert classify_intent("phishing email asked for my password") == "security_incident"


def test_answer_route_cites_source(tools: HelpdeskTools) -> None:
    out = build_graph(tools).invoke({"question": "How do I reset my password?", "user": "asha"})
    assert out["route"] == "answer"
    assert "password_reset.md" in out["answer"]
    assert "ticket_id" not in out
    assert out["trace"][0] == "classify:password_reset"


def test_security_incident_escalates_as_critical(tools: HelpdeskTools) -> None:
    out = build_graph(tools).invoke(
        {"question": "I think ransomware is encrypting my files", "user": "asha"}
    )
    assert out["route"] == "escalate"
    ticket = tools.get_ticket(out["ticket_id"])["ticket"]
    assert ticket["priority"] == "critical" and ticket["user"] == "asha"
    assert "security_incident.md" in ticket["summary"]


def test_out_of_scope_questions_open_a_ticket(tools: HelpdeskTools) -> None:
    out = build_graph(tools).invoke({"question": "Book me a flight to Delhi", "user": "asha"})
    assert out["route"] == "escalate" and out["intent"] == "other"
    assert out["ticket_id"] == 1


def test_low_retrieval_confidence_escalates(tools: HelpdeskTools) -> None:
    app = build_graph(tools, min_confidence=0.99)  # nothing can be that confident
    out = app.invoke({"question": "How do I connect to the VPN?", "user": "asha"})
    assert out["route"] == "escalate"


def test_search_tool_failure_escalates_with_reason(backend: TicketBackend, sleeps: list[float]) -> None:
    class Down:
        def search(self, *args, **kwargs):
            raise TransientToolError("index offline")

    tools = HelpdeskTools(Down(), backend, "test-key", sleep=sleeps.append)  # type: ignore[arg-type]
    out = build_graph(tools).invoke({"question": "vpn is down", "user": "asha"})
    assert out["route"] == "escalate"
    assert "retrieve:error" in out["trace"]
    assert "unavailable" in tools.get_ticket(out["ticket_id"])["ticket"]["summary"]


def test_ticket_service_outage_gives_a_graceful_fallback(
    tools: HelpdeskTools, backend: TicketBackend
) -> None:
    backend.fail_next = 100
    out = build_graph(tools).invoke({"question": "I got hacked", "user": "asha"})
    assert out["route"] == "escalate" and "ticket_id" not in out
    assert "it-support@example.com" in out["answer"]
    assert any(step.startswith("ticket_error") for step in out["trace"])


def test_optional_llm_hook_rewrites_the_answer(tools: HelpdeskTools) -> None:
    seen: dict[str, object] = {}

    def fake_llm(question: str, passages: list[str]) -> str:
        seen["question"], seen["passages"] = question, passages
        return "LLM says: use the Identity Portal."

    out = build_graph(tools, llm=fake_llm).invoke({"question": "forgot my password", "user": "a"})
    assert out["answer"].startswith("LLM says")
    assert seen["question"] == "forgot my password" and seen["passages"]
