"""Lexical BM25 retrieval backed by bm25s (fast, pure-numpy BM25)."""

from __future__ import annotations

import bm25s

from .base import Corpus, Queries, Run


class BM25Retriever:
    """Classic bag-of-words retrieval. Strong on exact terms, rare tokens, and IDs
    -- the half of relevance that dense embeddings routinely miss."""

    name = "bm25"

    def __init__(self, stopwords: str = "en") -> None:
        self.stopwords = stopwords
        self._bm25: bm25s.BM25 | None = None
        self._doc_ids: list[str] = []

    def index(self, corpus: Corpus) -> None:
        self._doc_ids = list(corpus.keys())
        texts = [
            f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip()
            for d in self._doc_ids
        ]
        tokens = bm25s.tokenize(texts, stopwords=self.stopwords, show_progress=False)
        self._bm25 = bm25s.BM25()
        self._bm25.index(tokens, show_progress=False)

    def search(self, queries: Queries, top_k: int = 1000) -> Run:
        if self._bm25 is None:
            raise RuntimeError("index() must be called before search()")
        qids = list(queries.keys())
        qtokens = bm25s.tokenize(
            [queries[q] for q in qids], stopwords=self.stopwords, show_progress=False
        )
        k = min(top_k, len(self._doc_ids))
        results, scores = self._bm25.retrieve(qtokens, k=k, show_progress=False)
        run: Run = {}
        for i, qid in enumerate(qids):
            run[qid] = {self._doc_ids[int(results[i][j])]: float(scores[i][j]) for j in range(k)}
        return run
