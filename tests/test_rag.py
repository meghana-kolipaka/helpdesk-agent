from __future__ import annotations

import pytest

from helpdesk.rag import Chunk, KnowledgeBase, chunk_markdown, hashing_embedder, tokenize
from helpdesk.mcp_server import DEFAULT_KB_DIR

DOC = """# Printers

## Setup
Install the driver and add the printer from settings.

## Jams
Open the rear tray and remove the paper slowly.
"""


def test_tokenize_lowercases_and_drops_stopwords() -> None:
    assert tokenize("How do I reset THE Password?") == ["reset", "password"]


def test_chunking_is_heading_aware_and_prefixed() -> None:
    chunks = chunk_markdown("printers.md", DOC)
    assert [c.index for c in chunks] == [0, 1]
    assert chunks[0].text.startswith("Printers - Setup:")
    assert chunks[1].text.startswith("Printers - Jams:")


def test_chunking_splits_long_sections() -> None:
    long_doc = "# T\n\n## S\n" + " ".join(f"word{i}" for i in range(100))
    chunks = chunk_markdown("t.md", long_doc, max_words=40)
    assert len(chunks) == 3
    assert all(len(c.text.split()) <= 45 for c in chunks)  # 40 words + prefix


def test_embedder_returns_unit_vectors_and_is_deterministic() -> None:
    a = hashing_embedder("reset my password")
    b = hashing_embedder("reset my password")
    assert a.shape == (1024,)
    assert (a == b).all()
    assert abs(float((a * a).sum()) - 1.0) < 1e-5


def test_embedder_handles_text_with_no_tokens() -> None:
    assert float(abs(hashing_embedder("?!")).sum()) == 0.0


@pytest.mark.parametrize(
    ("query", "doc"),
    [
        ("how do I reset my password", "password_reset.md"),
        ("vpn certificate expired", "vpn_access.md"),
        ("shared mailbox access", "email_mailbox.md"),
    ],
)
def test_search_finds_the_right_document(kb: KnowledgeBase, query: str, doc: str) -> None:
    assert kb.search(query, k=1)[0].chunk.doc == doc


def test_search_respects_min_score_and_empty_query(kb: KnowledgeBase) -> None:
    assert kb.search("   ") == []
    assert kb.search("zzzz qqqq", k=3, min_score=0.5) == []


def test_k_is_clamped_to_corpus_size(kb: KnowledgeBase) -> None:
    assert len(kb.search("password", k=1000)) == len(kb)


def test_empty_knowledge_base_is_rejected() -> None:
    with pytest.raises(ValueError):
        KnowledgeBase([])


def test_missing_directory_content_is_reported(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        KnowledgeBase.from_directory(tmp_path)


def test_custom_embedder_is_used() -> None:
    calls: list[str] = []

    def spy(text: str):
        calls.append(text)
        return hashing_embedder(text)

    kb = KnowledgeBase([Chunk("a.md", 0, "alpha beta")], embedder=spy)
    kb.search("alpha")
    assert calls == ["alpha beta", "alpha"]
    assert len(KnowledgeBase.from_directory(DEFAULT_KB_DIR)) >= 7
