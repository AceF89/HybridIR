"""LLM-as-judge relevance scoring.

The BEIR metrics score a run against human ``qrels``. But qrels are *sparse*: most
query-document pairs are simply unjudged, not judged irrelevant. So Recall and nDCG
systematically under-count good results the annotators never saw -- a real problem
when comparing a new retriever that surfaces different documents.

An LLM judge is a cheap second opinion. Show it each top-ranked passage, ask a
yes/no relevance call, and report the fraction judged relevant (LLM-judged P@k).
It is not ground truth; it is a sanity signal that tracks real quality and catches
the unjudged-but-relevant hits that qrels miss. Behind a flag and an API key.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..llm import LLMClient
from ..retrievers.base import Corpus, Queries, Run

_JUDGE_SYSTEM = (
    "You judge whether a passage is relevant to a search query -- i.e. whether it "
    "helps answer or address the query. Reply with exactly one word: YES or NO."
)


def _is_yes(reply: str) -> bool:
    return reply.strip().lower().startswith("y")


@dataclass
class JudgeResult:
    mean: float  # LLM-judged precision@k, averaged over queries
    k: int
    per_query: dict[str, float]


def judge_run(
    client: LLMClient,
    corpus: Corpus,
    queries: Queries,
    run: Run,
    k: int = 10,
) -> JudgeResult:
    """Return the LLM-judged precision@k, averaged over queries and per query."""
    per_query: dict[str, float] = {}
    for qid, q in queries.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        if not ranked:
            per_query[qid] = 0.0
            continue
        hits = 0
        for doc_id, _ in ranked:
            d = corpus.get(doc_id, {})
            passage = f"{d.get('title', '')} {d.get('text', '')}".strip()
            verdict = client.complete(
                f"Query: {q}\n\nPassage: {passage}\n\nRelevant?",
                system=_JUDGE_SYSTEM,
                max_tokens=4,
            )
            hits += int(_is_yes(verdict))
        per_query[qid] = hits / len(ranked)
    mean = sum(per_query.values()) / len(per_query) if per_query else 0.0
    return JudgeResult(mean=mean, k=k, per_query=per_query)
