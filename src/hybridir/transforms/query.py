"""LLM query transforms applied *before* retrieval.

Both tackle the same problem -- a short query and a relevant document often share
very few words -- from opposite ends:

* **Rewrite** cleans and expands the query itself into a keyword-rich search string.
* **HyDE** (Gao et al., 2022) asks the model to *hallucinate* a passage that would
  answer the query, then retrieves with that passage. A fake-but-plausible document
  sits much closer to the real relevant documents in both lexical and dense space
  than the bare question does.

Each returns a new ``Queries`` mapping, so it drops straight into the pipeline in
front of any retriever.
"""
from __future__ import annotations

from ..llm import LLMClient
from ..retrievers.base import Queries

_REWRITE_SYSTEM = (
    "You rewrite a search query to maximize retrieval quality. Output only the "
    "rewritten query: expand abbreviations, add salient synonyms and key terms, "
    "and drop filler. No preamble, no quotes, one line."
)

_HYDE_SYSTEM = (
    "You write a short, factual passage (2-3 sentences) that directly answers the "
    "user's question, as if excerpted from a relevant document. Output only the "
    "passage. It is fine to be specific; it need not be verified."
)


def rewrite_queries(client: LLMClient, queries: Queries, *, keep_original: bool = True) -> Queries:
    """Rewrite each query into a keyword-rich search string."""
    out: Queries = {}
    for qid, q in queries.items():
        rewritten = client.complete(q, system=_REWRITE_SYSTEM).strip()
        out[qid] = f"{q} {rewritten}".strip() if keep_original else (rewritten or q)
    return out


def hyde_expand(client: LLMClient, queries: Queries, *, keep_original: bool = True) -> Queries:
    """Replace each query with a hypothetical answer passage (optionally appended)."""
    out: Queries = {}
    for qid, q in queries.items():
        passage = client.complete(q, system=_HYDE_SYSTEM).strip()
        out[qid] = f"{q} {passage}".strip() if keep_original else (passage or q)
    return out
