"""Assemble retrievers from a config, run retrieval -> fusion -> (rerank), and evaluate."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import PipelineConfig
from .datasets import load_beir
from .eval import evaluate
from .fusion import reciprocal_rank_fusion
from .retrievers.base import Corpus, Queries, Retriever, Run


def build_retrievers(cfg: PipelineConfig) -> list[Retriever]:
    """Instantiate the enabled retrievers (lazy imports keep torch/SPLADE optional)."""
    built: list[Retriever] = []
    if cfg.retrievers.bm25.enabled:
        from .retrievers.bm25 import BM25Retriever

        built.append(BM25Retriever())
    if cfg.retrievers.dense.enabled:
        from .retrievers.dense import DenseRetriever

        built.append(DenseRetriever(cfg.retrievers.dense.model))
    if cfg.retrievers.splade.enabled:
        from .retrievers.splade import SpladeRetriever

        built.append(SpladeRetriever(cfg.retrievers.splade.model))
    return built


def _rerank(cfg: PipelineConfig, corpus: Corpus, queries: Queries, run: Run) -> Run:
    from .rerank.cross_encoder import CrossEncoderReranker

    reranker = CrossEncoderReranker(cfg.rerank.model, top_k=cfg.rerank.top_k)
    return reranker.rerank(queries, corpus, run)


def _apply_transforms(cfg: PipelineConfig, queries: Queries) -> Queries:
    """Rewrite / HyDE-expand the queries if enabled. Builds an LLM client only then."""
    if not (cfg.transforms.rewrite or cfg.transforms.hyde):
        return queries
    from .llm import AnthropicClient
    from .transforms.query import hyde_expand, rewrite_queries

    client = AnthropicClient()
    if cfg.transforms.rewrite:
        queries = rewrite_queries(client, queries)
    if cfg.transforms.hyde:
        queries = hyde_expand(client, queries)
    return queries


@dataclass
class RunResult:
    metrics: dict[str, float]
    retrievers: list[str]
    reranked: bool
    transformed: bool
    n_docs: int
    n_queries: int
    final_run: Run


def run_pipeline(
    cfg: PipelineConfig,
    data_dir: str | Path,
    candidate_k: int = 1000,
    judge_k: int | None = None,
) -> RunResult:
    corpus, queries, qrels = load_beir(data_dir, cfg.split)
    orig_queries = dict(queries)  # keep the real queries for judging
    search_queries = _apply_transforms(cfg, queries)
    transformed = bool(cfg.transforms.rewrite or cfg.transforms.hyde)

    retrievers = build_retrievers(cfg)
    if not retrievers:
        raise ValueError("no retriever is enabled in the config")

    runs = []
    for r in retrievers:
        r.index(corpus)
        runs.append(r.search(search_queries, top_k=candidate_k))
    fused = runs[0] if len(runs) == 1 else reciprocal_rank_fusion(runs, k=cfg.fusion.k)

    reranked = False
    if cfg.rerank.enabled:
        fused = _rerank(cfg, corpus, search_queries, fused)
        reranked = True

    metrics = evaluate(qrels, fused, cfg.eval.metrics)
    if judge_k:
        from .eval.judge import judge_run
        from .llm import AnthropicClient

        judged = judge_run(AnthropicClient(), corpus, orig_queries, fused, k=judge_k)
        metrics = {**metrics, f"llm_p@{judge_k}": judged.mean}

    return RunResult(
        metrics=metrics,
        retrievers=[r.name for r in retrievers],
        reranked=reranked,
        transformed=transformed,
        n_docs=len(corpus),
        n_queries=len(orig_queries),
        final_run=fused,
    )


def run_ablation(
    cfg: PipelineConfig, data_dir: str | Path, candidate_k: int = 1000
) -> tuple[dict[str, dict[str, float]], int, int]:
    """Score each enabled retriever alone, their RRF fusion, and fusion+rerank."""
    corpus, queries, qrels = load_beir(data_dir, cfg.split)
    queries = _apply_transforms(cfg, queries)
    retrievers = build_retrievers(cfg)
    if not retrievers:
        raise ValueError("no retriever is enabled in the config")

    named_runs: dict[str, Run] = {}
    for r in retrievers:
        r.index(corpus)
        named_runs[r.name] = r.search(queries, top_k=candidate_k)

    results = {name: evaluate(qrels, run, cfg.eval.metrics) for name, run in named_runs.items()}

    if len(named_runs) > 1:
        fused = reciprocal_rank_fusion(list(named_runs.values()), k=cfg.fusion.k)
        results["hybrid(rrf)"] = evaluate(qrels, fused, cfg.eval.metrics)
    else:
        fused = next(iter(named_runs.values()))

    if cfg.rerank.enabled:
        label = "hybrid(rrf)+rerank" if len(named_runs) > 1 else f"{next(iter(named_runs))}+rerank"
        results[label] = evaluate(qrels, _rerank(cfg, corpus, queries, fused), cfg.eval.metrics)

    return results, len(corpus), len(queries)
