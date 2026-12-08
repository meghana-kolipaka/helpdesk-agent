"""Enterprise tool wrappers used by both the LangGraph agent and the MCP server.

The ticket backend stands in for an enterprise data source (a ticketing API). It
requires an API key and can fail transiently, so the wrappers demonstrate:

* retry with exponential backoff for transient failures only,
* auth integration (API key read from the environment, constant-time compare),
* failure handling that returns structured errors instead of raising to callers.
"""

from __future__ import annotations

import hmac
import logging
import os
import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from helpdesk.rag import KnowledgeBase

log = logging.getLogger(__name__)

T = TypeVar("T")

PRIORITIES = ("low", "medium", "high", "critical")
API_KEY_ENV = "HELPDESK_API_KEY"


class ToolError(Exception):
    """Base class for tool failures."""


class AuthError(ToolError):
    """Credentials are missing or rejected. Never retried."""


class ValidationError(ToolError):
    """The caller supplied bad input. Never retried."""


class TransientToolError(ToolError):
    """A temporary failure (timeout, lock, 5xx). Safe to retry."""


def call_with_retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 0.2,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``fn`` and retry on ``TransientToolError`` with exponential backoff.

    Non-transient errors (auth, validation) propagate immediately. After the last
    attempt the final transient error is re-raised.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except TransientToolError as exc:
            if attempt == attempts:
                log.warning("giving up after %d attempts: %s", attempts, exc)
                raise
            delay = base_delay * (2 ** (attempt - 1))
            log.info("transient failure (%s); retry %d in %.2fs", exc, attempt, delay)
            sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


@dataclass(frozen=True)
class Ticket:
    id: int
    user: str
    summary: str
    priority: str
    status: str
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user": self.user,
            "summary": self.summary,
            "priority": self.priority,
            "status": self.status,
            "created_at": self.created_at,
        }


class TicketBackend:
    """SQLite-backed ticketing service that requires an API key.

    ``fail_next`` lets tests simulate transient outages deterministically.
    """

    def __init__(self, api_key: str, db_path: str = ":memory:") -> None:
        self._api_key = api_key
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS tickets ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, user TEXT NOT NULL, summary TEXT NOT NULL, "
            "priority TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open', "
            "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        self._db.commit()
        self.fail_next = 0

    def _check(self, api_key: str | None) -> None:
        if not api_key or not hmac.compare_digest(api_key, self._api_key):
            raise AuthError("invalid or missing API key")
        if self.fail_next > 0:
            self.fail_next -= 1
            raise TransientToolError("ticket service temporarily unavailable")

    def create(self, api_key: str | None, user: str, summary: str, priority: str) -> Ticket:
        self._check(api_key)
        cur = self._db.execute(
            "INSERT INTO tickets (user, summary, priority) VALUES (?, ?, ?)",
            (user, summary, priority),
        )
        self._db.commit()
        if cur.lastrowid is None:  # pragma: no cover - sqlite always sets it after INSERT
            raise ToolError("insert did not return a row id")
        return self._fetch(cur.lastrowid)

    def get(self, api_key: str | None, ticket_id: int) -> Ticket | None:
        self._check(api_key)
        try:
            return self._fetch(ticket_id)
        except LookupError:
            return None

    def _fetch(self, ticket_id: int) -> Ticket:
        row = self._db.execute(
            "SELECT id, user, summary, priority, status, created_at FROM tickets WHERE id = ?",
            (ticket_id,),
        ).fetchone()
        if row is None:
            raise LookupError(ticket_id)
        return Ticket(*row)


class HelpdeskTools:
    """The tool surface exposed to the agent and over MCP.

    Every method returns a plain dict with an ``ok`` flag so callers (an LLM
    agent, an MCP client) always receive a structured result, never a traceback.
    """

    def __init__(
        self,
        kb: KnowledgeBase,
        backend: TicketBackend,
        api_key: str | None = None,
        *,
        attempts: int = 3,
        base_delay: float = 0.2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._kb = kb
        self._backend = backend
        self._api_key = api_key if api_key is not None else os.environ.get(API_KEY_ENV)
        self._attempts = attempts
        self._base_delay = base_delay
        self._sleep = sleep

    def _guarded(self, name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            return call_with_retry(
                fn, attempts=self._attempts, base_delay=self._base_delay, sleep=self._sleep
            )
        except AuthError as exc:
            return {"ok": False, "tool": name, "error": "auth_failed", "detail": str(exc)}
        except ValidationError as exc:
            return {"ok": False, "tool": name, "error": "invalid_input", "detail": str(exc)}
        except TransientToolError as exc:
            return {"ok": False, "tool": name, "error": "unavailable", "detail": str(exc)}
        except Exception as exc:  # last-resort guard: tools must not crash the agent
            log.exception("unexpected failure in %s", name)
            return {"ok": False, "tool": name, "error": "internal_error", "detail": str(exc)}

    def search_kb(self, query: str, k: int = 3, min_score: float = 0.0) -> dict[str, Any]:
        """Semantic search over the IT knowledge base."""

        def run() -> dict[str, Any]:
            if not query or not query.strip():
                raise ValidationError("query must not be empty")
            if not 1 <= k <= 10:
                raise ValidationError("k must be between 1 and 10")
            hits = self._kb.search(query, k=k, min_score=min_score)
            return {
                "ok": True,
                "results": [
                    {"doc": h.chunk.doc, "score": round(h.score, 4), "text": h.chunk.text}
                    for h in hits
                ],
            }

        return self._guarded("search_kb", run)

    def create_ticket(self, user: str, summary: str, priority: str = "medium") -> dict[str, Any]:
        """Create a support ticket in the ticketing backend."""

        def run() -> dict[str, Any]:
            if not user.strip() or not summary.strip():
                raise ValidationError("user and summary are required")
            if priority not in PRIORITIES:
                raise ValidationError(f"priority must be one of {', '.join(PRIORITIES)}")
            ticket = self._backend.create(self._api_key, user.strip(), summary.strip(), priority)
            return {"ok": True, "ticket": ticket.as_dict()}

        return self._guarded("create_ticket", run)

    def get_ticket(self, ticket_id: int) -> dict[str, Any]:
        """Fetch a ticket by id."""

        def run() -> dict[str, Any]:
            ticket = self._backend.get(self._api_key, ticket_id)
            if ticket is None:
                return {"ok": False, "tool": "get_ticket", "error": "not_found",
                        "detail": f"no ticket with id {ticket_id}"}
            return {"ok": True, "ticket": ticket.as_dict()}

        return self._guarded("get_ticket", run)
