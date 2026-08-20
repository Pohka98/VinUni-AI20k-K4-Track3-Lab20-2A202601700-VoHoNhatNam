"""Search client abstraction for ResearcherAgent.

Two providers:

- ``tavily``: real web search via the Tavily API, used when ``TAVILY_API_KEY`` is set.
- ``offline_corpus``: keyword search over ``ai_agent_offline_research_corpus_v2/``, used as the
  default and as a fallback if Tavily errors out. It has no network dependency, which keeps the
  lab runnable offline and matches the corpus's own suggested benchmark rule (retrieval limited
  to embedded knowledge, no live browsing).
"""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)

_CORPUS_DIR = Path(__file__).resolve().parents[3] / "ai_agent_offline_research_corpus_v2" / "topics"
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "and",
    "or",
    "for",
    "to",
    "in",
    "on",
    "with",
    "is",
    "are",
    "write",
    "summary",
    "summarize",
    "explain",
    "research",
    "about",
    "into",
    "state",
    "art",
    "compare",
    "words",
    "word",
}


def _tokenize(text: str) -> set[str]:
    return {tok for tok in _WORD_RE.findall(text.lower()) if tok not in _STOPWORDS}


class _CorpusDocument:
    __slots__ = ("title", "url", "snippet", "metadata", "tokens")

    def __init__(self, title: str, url: str | None, snippet: str, metadata: dict[str, Any]) -> None:
        self.title = title
        self.url = url
        self.snippet = snippet
        self.metadata = metadata
        self.tokens = _tokenize(f"{title} {snippet}")


@lru_cache(maxsize=1)
def _load_corpus_index() -> list[_CorpusDocument]:
    documents: list[_CorpusDocument] = []
    if not _CORPUS_DIR.exists():
        logger.warning("Offline corpus directory not found at %s", _CORPUS_DIR)
        return documents

    for path in sorted(_CORPUS_DIR.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Skipping unreadable corpus file %s: %s", path.name, exc)
            continue

        topic_slug = path.stem
        kb = data.get("knowledge_base", {})
        for article in kb.get("knowledge_articles", []):
            documents.append(
                _CorpusDocument(
                    title=article.get("title", "Untitled article"),
                    url=None,
                    snippet=(article.get("content", "") or "")[:600],
                    metadata={
                        "source_id": f"{topic_slug}:{article.get('article_id')}",
                        "kind": "knowledge_article",
                        "topic_file": path.name,
                        "is_synthetic": False,
                    },
                )
            )
        for source in kb.get("source_documents", []):
            documents.append(
                _CorpusDocument(
                    title=source.get("title", "Untitled source"),
                    url=source.get("provenance_url"),
                    snippet=(source.get("full_text", "") or "")[:600],
                    metadata={
                        "source_id": f"{topic_slug}:{source.get('document_id')}",
                        "kind": "source_document",
                        "topic_file": path.name,
                        "is_synthetic": bool(source.get("is_synthetic", False)),
                    },
                )
            )
    return documents


class SearchClient:
    """Provider-agnostic search client."""

    def __init__(self) -> None:
        self._settings = get_settings()

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""

        if self._settings.tavily_api_key:
            try:
                return self._search_tavily(query, max_results)
            except Exception as exc:  # noqa: BLE001 - deliberate fallback boundary
                logger.warning("Tavily search failed, falling back to offline corpus: %s", exc)

        return self._search_offline_corpus(query, max_results)

    def _search_tavily(self, query: str, max_results: int) -> list[SourceDocument]:
        import requests

        response = requests.post(
            "https://api.tavily.com/search",
            json={
                "api_key": self._settings.tavily_api_key,
                "query": query,
                "max_results": max_results,
            },
            timeout=self._settings.timeout_seconds,
        )
        response.raise_for_status()
        results = response.json().get("results", [])
        return [
            SourceDocument(
                title=item.get("title", "Untitled"),
                url=item.get("url"),
                snippet=(item.get("content", "") or "")[:600],
                metadata={"source_id": item.get("url"), "kind": "web", "is_synthetic": False},
            )
            for item in results[:max_results]
        ]

    def _search_offline_corpus(self, query: str, max_results: int) -> list[SourceDocument]:
        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[float, _CorpusDocument]] = []
        for doc in _load_corpus_index():
            overlap = query_tokens & doc.tokens
            if not overlap:
                continue
            score = len(overlap) / len(query_tokens)
            scored.append((score, doc))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        top = scored[:max_results]
        return [
            SourceDocument(title=doc.title, url=doc.url, snippet=doc.snippet, metadata=doc.metadata)
            for _, doc in top
        ]
