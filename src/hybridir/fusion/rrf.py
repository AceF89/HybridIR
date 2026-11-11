"""Reciprocal Rank Fusion (Cormack et al., 2009).

Combines several ranked lists into one by summing 1 / (k + rank) across lists.
It needs only the *ranks*, so heterogeneous scorers (BM25 scores, cosine
similarities, SPLADE dot products) fuse without any score normalization -- which
is exactly why RRF is the robust default for hybrid retrieval.
"""

from __future__ import annotations

Run = dict[str, dict[str, float]]


def reciprocal_rank_fusion(runs: list[Run], k: int = 60) -> Run:
    """Fuse multiple runs. ``k`` dampens the influence of top ranks (60 is standard)."""
    if not runs:
        return {}
    qids: set[str] = set()
    for r in runs:
        qids.update(r.keys())

    fused: Run = {}
    for qid in qids:
        scores: dict[str, float] = {}
        for r in runs:
            docs = r.get(qid)
            if not docs:
                continue
            ranked = sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))
            for rank, (doc_id, _score) in enumerate(ranked, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        fused[qid] = scores
    return fused
