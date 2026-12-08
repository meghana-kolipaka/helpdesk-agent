"""Retrieval-augmented generation building blocks.

Pipeline: load markdown docs -> split into chunks -> embed -> store in a FAISS
index -> retrieve the top-k chunks for a query.

The default embedder is a deterministic hashing embedder so the project runs
offline and tests are reproducible. Any callable matching ``Embedder`` (for
example a sentence-transformers or hosted embedding model) can be swapped in.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import faiss
import numpy as np

Embedder = Callable[[str], np.ndarray]

EMBED_DIM = 1024
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i if in is it me my of on or "
    "so that the their there this to us was we what when which will with you your "
    "can do does did not no should would could".split()
)


@dataclass(frozen=True)
class Chunk:
    """A retrievable piece of a document."""

    doc: str
    index: int
    text: str


@dataclass(frozen=True)
class Hit:
    """A retrieved chunk with its similarity score (cosine, 0..1 for text)."""

    chunk: Chunk
    score: float


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


def _light_stem(token: str) -> str:
    """Very small suffix stripper so 'connecting' and 'connect' collide."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _features(text: str) -> list[str]:
    tokens = [_light_stem(t) for t in tokenize(text)]
    return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]


def _bucket(feature: str, dim: int) -> tuple[int, float]:
    h = zlib.crc32(feature.encode("utf-8"))
    return h % dim, (1.0 if (h >> 31) & 1 else -1.0)


class HashingEmbedder:
    """Signed feature-hashing embedder over unigrams and bigrams (L2-normalised).

    With ``use_idf=True`` the embedder learns inverse-document-frequency weights from
    the corpus in ``fit`` so rare, discriminative terms (for example "ransomware")
    count for more than words that appear everywhere. ``KnowledgeBase`` calls
    ``fit`` automatically when the embedder provides it.
    """

    def __init__(self, dim: int = EMBED_DIM, use_idf: bool = True) -> None:
        self.dim = dim
        self.use_idf = use_idf
        self._idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        if not self.use_idf:
            return self
        n = len(texts)
        df: dict[str, int] = {}
        for text in texts:
            for feature in set(_features(text)):
                df[feature] = df.get(feature, 0) + 1
        self._idf = {f: math.log((n + 1) / (c + 1)) + 1.0 for f, c in df.items()}
        return self

    def __call__(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feature in _features(text):
            idx, sign = _bucket(feature, self.dim)
            weight = self._idf.get(feature, 1.0) if self.use_idf else 1.0
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec


def hashing_embedder(text: str, dim: int = EMBED_DIM) -> np.ndarray:
    """Stateless hashing embedding (no IDF). Kept as a simple baseline."""
    return HashingEmbedder(dim=dim, use_idf=False)(text)


def chunk_markdown(doc: str, text: str, max_words: int = 90) -> list[Chunk]:
    """Split markdown into heading-aware chunks of at most ``max_words`` words.

    Each chunk keeps its document title and section heading as a prefix so a
    chunk is understandable on its own.
    """
    title = ""
    heading = ""
    sections: list[tuple[str, list[str]]] = []
    body: list[str] = []

    def flush() -> None:
        if body:
            sections.append((heading, body[:]))
            body.clear()

    for line in text.splitlines():
        if line.startswith("# "):
            flush()
            title = line[2:].strip()
            heading = ""
        elif line.startswith("## "):
            flush()
            heading = line[3:].strip()
        elif line.strip():
            body.append(line.strip())
    flush()

    chunks: list[Chunk] = []
    for section_heading, lines in sections:
        words = " ".join(lines).split()
        prefix = " - ".join(p for p in (title, section_heading) if p)
        for start in range(0, len(words), max_words):
            piece = " ".join(words[start : start + max_words])
            chunks.append(Chunk(doc=doc, index=len(chunks), text=f"{prefix}: {piece}"))
    return chunks


class KnowledgeBase:
    """A FAISS-backed semantic index over a folder of markdown documents."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder | None = None) -> None:
        if not chunks:
            raise ValueError("KnowledgeBase needs at least one chunk")
        embedder = embedder if embedder is not None else HashingEmbedder()
        fit = getattr(embedder, "fit", None)
        if callable(fit):
            fit([c.text for c in chunks])
        self._chunks = chunks
        self._embedder = embedder
        matrix = np.vstack([embedder(c.text) for c in chunks]).astype(np.float32)
        self._index = faiss.IndexFlatIP(matrix.shape[1])  # inner product == cosine (unit vectors)
        self._index.add(matrix)

    @classmethod
    def from_directory(
        cls, path: str | Path, embedder: Embedder | None = None, max_words: int = 90
    ) -> "KnowledgeBase":
        folder = Path(path)
        files = sorted(folder.glob("*.md"))
        if not files:
            raise FileNotFoundError(f"No markdown documents found in {folder}")
        chunks: list[Chunk] = []
        for file in files:
            for chunk in chunk_markdown(file.name, file.read_text(encoding="utf-8"), max_words):
                chunks.append(Chunk(doc=chunk.doc, index=len(chunks), text=chunk.text))
        return cls(chunks, embedder)

    def __len__(self) -> int:
        return len(self._chunks)

    def search(self, query: str, k: int = 3, min_score: float = 0.0) -> list[Hit]:
        """Return up to ``k`` chunks whose score is at least ``min_score``."""
        if not query.strip():
            return []
        k = max(1, min(k, len(self._chunks)))
        q = self._embedder(query).astype(np.float32).reshape(1, -1)
        scores, ids = self._index.search(q, k)
        hits = [
            Hit(chunk=self._chunks[i], score=float(s))
            for s, i in zip(scores[0], ids[0])
            if i != -1 and float(s) >= min_score
        ]
        return hits
