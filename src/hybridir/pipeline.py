"""Assemble the retrievers named in a config, run retrieval + fusion, and evaluate."""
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
        from .retrievers.dense import DenseRetriever  # lazy: only pull torch when needed

        built.append(DenseRetriever(cfg.retrievers.dense.model))
    if cfg.retrievers.splade.enabled:
        skipped.append("splade")  # roadmap step 6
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
    metrics = evaluate(qrels, fused, cfg.eval.metrics)
    return RunResult(
        metrics=metrics,
        retrievers=[r.name for r in retrievers],
        skipped=skipped,
        rerank_pending=cfg.rerank.enabled,  # cross-encoder lands in roadmap step 7
        n_docs=len(corpus),
        n_queries=len(queries),
    )


def run_ablation(
    cfg: PipelineConfig, data_dir: str | Path, candidate_k: int = 1000
) -> tuple[dict[str, dict[str, float]], int, int]:
    """Score each enabled retriever alone and (if >1) their RRF fusion -- the ablation."""
    corpus, queries, qrels = load_beir(data_dir, cfg.split)
    named_runs: dict[str, Run] = {}

    if cfg.retrievers.bm25.enabled:
        b = BM25Retriever()
        b.index(corpus)
        named_runs["bm25"] = b.search(queries, top_k=candidate_k)
    if cfg.retrievers.dense.enabled:
        from .retrievers.dense import DenseRetriever

        d = DenseRetriever(cfg.retrievers.dense.model)
        d.index(corpus)
        named_runs["dense"] = d.search(queries, top_k=candidate_k)

    results = {name: evaluate(qrels, run, cfg.eval.metrics) for name, run in named_runs.items()}
    if len(named_runs) > 1:
        fused = reciprocal_rank_fusion(list(named_runs.values()), k=cfg.fusion.k)
        results["hybrid(rrf)"] = evaluate(qrels, fused, cfg.eval.metrics)
    return results, len(corpus), len(queries)
