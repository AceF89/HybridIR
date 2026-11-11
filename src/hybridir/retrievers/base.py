"""Shared types and the Retriever protocol every backend implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

# doc_id -> {"title": ..., "text": ...}
Corpus = dict[str, dict[str, str]]
# query_id -> query string
Queries = dict[str, str]
# query_id -> {doc_id: score}
Run = dict[str, dict[str, float]]


@runtime_checkable
class Retriever(Protocol):
    """A retriever indexes a corpus once, then returns scored candidates per query."""

    name: str

    def index(self, corpus: Corpus) -> None: ...

    def search(self, queries: Queries, top_k: int = 1000) -> Run: ...
