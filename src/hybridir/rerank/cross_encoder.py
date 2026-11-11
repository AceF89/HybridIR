"""Cross-encoder reranking.

A bi-encoder embeds query and document *independently*; a cross-encoder feeds the
pair through the model *together*, so it can model term interactions directly. It
is far more accurate but far more expensive, so it runs only on the top-k fused
candidates -- the classic retrieve-then-rerank cascade.
"""
from __future__ import annotations

from ..retrievers.base import Corpus, Queries, Run


def _doc_text(corpus: Corpus, doc_id: str) -> str:
    d = corpus.get(doc_id, {})
    return f"{d.get('title', '')} {d.get('text', '')}".strip()


class CrossEncoderReranker:
    name = "cross-encoder"

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k: int = 100,
        batch_size: int = 64,
        max_length: int = 512,
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model
        self.top_k = top_k
        self.batch_size = batch_size
        self._ce = CrossEncoder(model, max_length=max_length)

    def rerank(self, queries: Queries, corpus: Corpus, run: Run, top_k: int | None = None) -> Run:
        top_k = top_k or self.top_k
        out: Run = {}
        for qid, docs in run.items():
            ranked = sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))
            head, tail = ranked[:top_k], ranked[top_k:]
            if not head:
                out[qid] = dict(ranked)
                continue
            scores = self._ce.predict(
                [(queries[qid], _doc_text(corpus, d)) for d, _ in head],
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            reranked = sorted(
                ((d, float(s)) for (d, _), s in zip(head, scores, strict=True)),
                key=lambda kv: -kv[1],
            )
            new = dict(reranked)
            # keep the un-reranked tail strictly below the reranked head, in fused order
            base = min(new.values()) if new else 0.0
            for j, (d, _) in enumerate(tail):
                new[d] = base - 1.0 - j * 1e-6
            out[qid] = new
        return out
