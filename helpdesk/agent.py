"""LangGraph helpdesk agent.

Graph:  classify -> retrieve -> (answer | escalate) -> END

* classify:  rule-based intent + priority detection (deterministic, no API key needed)
* retrieve:  calls the ``search_kb`` tool
* answer:    returns an extractive answer with a citation when retrieval is confident
* escalate:  opens a ticket via ``create_ticket`` when the issue is risky, out of scope,
             low-confidence, or when a tool fails

An optional ``llm`` callable can rewrite the extractive answer; the graph and its
tests do not depend on one.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from helpdesk.tools import HelpdeskTools

MIN_CONFIDENCE = 0.15  # chosen from eval scores: in-scope >= ~0.2, off-topic <= ~0.06
ALWAYS_ESCALATE = {"security_incident", "hardware_fault"}

# Order matters: the first matching intent wins, so risky intents come first.
INTENT_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("security_incident", ("phishing", "ransomware", "malware", "compromised", "hacked",
                          "data leak", "virus", "suspicious email")),
    ("hardware_fault", ("swollen", "will not boot", "won't boot", "broken", "cracked",
                        "stolen", "lost laptop", "stopped working", "smoke")),
    ("password_reset", ("password", "locked", "sign-in", "sign in", "login", "log in")),
    ("vpn", ("vpn", "tunnel", "gateway")),
    ("network", ("wifi", "wi-fi", "network", "internet", "ethernet")),
    ("email", ("mailbox", "email", "outlook", "calendar", "inbox")),
    ("software", ("install", "software", "application", "app ", "license", "vs code")),
    ("hardware", ("laptop", "monitor", "keyboard", "mouse", "hardware", "device")),
]

PRIORITY_BY_INTENT = {"security_incident": "critical", "hardware_fault": "high"}


class AgentState(TypedDict, total=False):
    question: str
    user: str
    intent: str
    priority: str
    hits: list[dict[str, Any]]
    tool_error: str
    route: Literal["answer", "escalate"]
    answer: str
    ticket_id: int
    trace: list[str]


def classify_intent(question: str) -> str:
    text = f" {question.lower()} "
    for intent, keywords in INTENT_RULES:
        if any(re.search(rf"(?<![a-z]){re.escape(k.strip())}", text) for k in keywords):
            return intent
    return "other"


def build_graph(
    tools: HelpdeskTools,
    *,
    min_confidence: float = MIN_CONFIDENCE,
    llm: Callable[[str, list[str]], str] | None = None,
) -> CompiledStateGraph:
    """Compile the helpdesk agent graph."""

    def classify(state: AgentState) -> AgentState:
        intent = classify_intent(state["question"])
        return {
            "intent": intent,
            "priority": PRIORITY_BY_INTENT.get(intent, "medium"),
            "trace": state.get("trace", []) + [f"classify:{intent}"],
        }

    def retrieve(state: AgentState) -> AgentState:
        result = tools.search_kb(state["question"], k=3)
        trace = state.get("trace", [])
        if not result["ok"]:
            return {"hits": [], "tool_error": result["error"], "trace": trace + ["retrieve:error"]}
        hits = result["results"]
        top = hits[0]["score"] if hits else 0.0
        return {"hits": hits, "trace": trace + [f"retrieve:{len(hits)}hits:top={top:.2f}"]}

    def decide(state: AgentState) -> Literal["answer", "escalate"]:
        if state.get("tool_error") or state["intent"] in ALWAYS_ESCALATE or state["intent"] == "other":
            return "escalate"
        hits = state.get("hits", [])
        if not hits or hits[0]["score"] < min_confidence:
            return "escalate"
        return "answer"

    def answer(state: AgentState) -> AgentState:
        top = state["hits"][0]
        text = top["text"].split(": ", 1)[-1]
        if llm is not None:
            text = llm(state["question"], [h["text"] for h in state["hits"]])
        return {
            "route": "answer",
            "answer": f"{text}\n\n(Source: {top['doc']})",
            "trace": state.get("trace", []) + ["answer"],
        }

    def escalate(state: AgentState) -> AgentState:
        user = state.get("user", "unknown")
        reason = state.get("tool_error") or state["intent"]
        summary = f"[{state['intent']}] {state['question']} (escalated: {reason})"
        if state.get("hits"):
            summary += f" | related doc: {state['hits'][0]['doc']}"
        result = tools.create_ticket(user, summary, state["priority"])
        trace = state.get("trace", []) + ["escalate"]
        if result["ok"]:
            ticket = result["ticket"]
            return {
                "route": "escalate",
                "ticket_id": ticket["id"],
                "answer": (f"I've opened ticket #{ticket['id']} ({ticket['priority']} priority) "
                           "so the IT team can help you directly."),
                "trace": trace,
            }
        return {
            "route": "escalate",
            "answer": ("I couldn't reach the ticketing system just now. "
                       "Please email it-support@example.com and mention this request."),
            "trace": trace + [f"ticket_error:{result['error']}"],
        }

    graph = StateGraph(AgentState)
    graph.add_node("classify", classify)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("escalate", escalate)
    graph.add_edge(START, "classify")
    graph.add_edge("classify", "retrieve")
    graph.add_conditional_edges("retrieve", decide, {"answer": "answer", "escalate": "escalate"})
    graph.add_edge("answer", END)
    graph.add_edge("escalate", END)
    return graph.compile()


def main() -> None:
    """Interactive demo: python -m helpdesk.agent"""
    import os
    from helpdesk.mcp_server import DEFAULT_KB_DIR
    from helpdesk.rag import KnowledgeBase
    from helpdesk.tools import API_KEY_ENV, TicketBackend

    key = os.environ.get(API_KEY_ENV, "demo-key")
    tools = HelpdeskTools(KnowledgeBase.from_directory(DEFAULT_KB_DIR), TicketBackend(key), key)
    app = build_graph(tools)
    print("Helpdesk agent. Type a question (Ctrl-C to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if question:
            out = app.invoke({"question": question, "user": "demo.user"})
            print(out["answer"], f"\n[trace: {' -> '.join(out['trace'])}]")


if __name__ == "__main__":
    main()
