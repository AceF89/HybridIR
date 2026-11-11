"""Dense bi-encoder retrieval via sentence-transformers.

Encodes corpus and queries into a shared embedding space; relevance is cosine
similarity. Captures paraphrase and semantic matches that BM25 misses entirely.
For corpora this size exact search is instant; for millions of docs you swap the
brute-force dot product for an ANN index (FAISS/HNSW) behind the same interface.
"""
from __future__ import annotations

import numpy as np

from .base import Corpus, Queries, Run


class DenseRetriever:
    name = "dense"

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 64,
    ) -> None:
        # imported lazily so the core package (and CI) need no torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model
        self.batch_size = batch_size
        self._model = SentenceTransformer(model)
        self._doc_ids: list[str] = []
        self._emb: np.ndarray | None = None

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self._model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # so a dot product IS cosine similarity
            show_progress_bar=False,
        ).astype(np.float32)

    def index(self, corpus: Corpus) -> None:
        self._doc_ids = list(corpus.keys())
        texts = [
            f"{corpus[d].get('title', '')} {corpus[d].get('text', '')}".strip()
            for d in self._doc_ids
        ]
        self._emb = self._encode(texts)

    def search(self, queries: Queries, top_k: int = 1000) -> Run:
        if self._emb is None:
            raise RuntimeError("index() must be called before search()")
        qids = list(queries.keys())
        q = self._encode([queries[x] for x in qids])
        sims = q @ self._emb.T  # (n_queries, n_docs)
        k = min(top_k, len(self._doc_ids))
        run: Run = {}
        for i, qid in enumerate(qids):
            idx = np.argpartition(-sims[i], k - 1)[:k]
            idx = idx[np.argsort(-sims[i][idx])]
            run[qid] = {self._doc_ids[int(j)]: float(sims[i][j]) for j in idx}
        return run
