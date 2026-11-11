"""Typed pipeline configuration (mirrors configs/*.yaml)."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class BM25Cfg(BaseModel):
    enabled: bool = True


class DenseCfg(BaseModel):
    enabled: bool = True
    model: str = "sentence-transformers/all-MiniLM-L6-v2"


class SpladeCfg(BaseModel):
    enabled: bool = False
    model: str = "naver/splade-cocondenser-ensembledistil"


class RetrieversCfg(BaseModel):
    bm25: BM25Cfg = BM25Cfg()
    dense: DenseCfg = DenseCfg()
    splade: SpladeCfg = SpladeCfg()


class FusionCfg(BaseModel):
    method: str = "rrf"
    k: int = 60


class RerankCfg(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k: int = 100


class TransformsCfg(BaseModel):
    hyde: bool = False
    rewrite: bool = False


class EvalCfg(BaseModel):
    metrics: list[str] = Field(default_factory=lambda: ["ndcg@10", "recall@100", "mrr@10", "map"])


class PipelineConfig(BaseModel):
    dataset: str
    split: str = "test"
    retrievers: RetrieversCfg = RetrieversCfg()
    fusion: FusionCfg = FusionCfg()
    rerank: RerankCfg = RerankCfg()
    transforms: TransformsCfg = TransformsCfg()
    eval: EvalCfg = EvalCfg()


def load_config(path: str | Path) -> PipelineConfig:
    data = yaml.safe_load(Path(path).read_text())
    return PipelineConfig(**data)
