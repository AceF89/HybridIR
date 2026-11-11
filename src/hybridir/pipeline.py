"""Assemble the retrievers named in a config, run retrieval + fusion, and evaluate.

Adding a backend (dense, SPLADE) or the reranker later needs no change here beyond
registering it: the pipeline already fuses N runs and scores the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import PipelineConfig
from .datasets import load_beir
from .eval import evaluate
from .fusion import reciprocal_rank_fusion
from .retrievers.base import Retriever, Run
from .retrievers.bm25 import BM25Retriever


def build_retrievers(cfg: PipelineConfig) -> tuple[list[Retriever], list[str]]:
    """Return (implemented+enabled retrievers, names enabled but not yet implemented)."""
    built: list[Retriever] = []
    skipped: list[str] = []
    if cfg.retrievers.bm25.enabled:
        built.append(BM25Retriever())
    if cfg.retrievers.dense.enabled:
        skipped.append("dense")  # roadmap step 5
    if cfg.retrievers.splade.enabled:
        skipped.append("splade")  # roadmap step 5
    return built, skipped


@dataclass
class RunResult:
    metrics: dict[str, float]
    retrievers: list[str]
    skipped: list[str]
    rerank_pending: bool
    n_docs: int
    n_queries: int


def run_pipeline(cfg: PipelineConfig, data_dir: str | Path, candidate_k: int = 1000) -> RunResult:
    corpus, queries, qrels = load_beir(data_dir, cfg.split)
    retrievers, skipped = build_retrievers(cfg)
    if not retrievers:
        raise ValueError("no implemented retriever is enabled in the config")

    runs: list[Run] = []
    for r in retrievers:
        r.index(corpus)
        runs.append(r.search(queries, top_k=candidate_k))

    fused = runs[0] if len(runs) == 1 else reciprocal_rank_fusion(runs, k=cfg.fusion.k)
    rerank_pending = cfg.rerank.enabled  # cross-encoder lands in roadmap step 5
    metrics = evaluate(qrels, fused, cfg.eval.metrics)
    return RunResult(
        metrics=metrics,
        retrievers=[r.name for r in retrievers],
        skipped=skipped,
        rerank_pending=rerank_pending,
        n_docs=len(corpus),
        n_queries=len(queries),
    )
