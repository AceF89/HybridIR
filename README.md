# HybridIR

![CI](https://github.com/AceF89/HybridIR/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10--3.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A **hybrid retrieval + reranking engine** with a rigorous IR evaluation harness. It fuses
lexical (**BM25**), dense (**bi-encoder**), and learned-sparse (**SPLADE**) retrieval with
**reciprocal rank fusion**, reranks the candidates with a **cross-encoder**, and measures
every configuration on **BEIR** with standard metrics (nDCG, Recall, MRR, MAP).

The goal is a from-scratch, measurable understanding of modern RAG retrieval — not a vector
store bolted onto an LLM. Every stage is swappable and independently benchmarked, so the
quality/latency tradeoffs are visible instead of assumed.

> **Scope & honesty.** Benchmarks run on standard BEIR datasets (SciFact, NFCorpus, FiQA) so
> numbers are reproducible and comparable to published literature. Dense embeddings run locally
> (sentence-transformers), so core retrieval works fully offline; the LLM-backed query
> transforms (HyDE, rewriting) and the faithfulness judge call an LLM behind flags.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> T{Query transforms\n(HyDE / rewrite, optional)}
    T --> BM25[BM25\nlexical]
    T --> DENSE[Dense bi-encoder\nsemantic]
    T --> SPLADE[SPLADE\nlearned sparse]
    BM25 --> F[Reciprocal Rank Fusion]
    DENSE --> F
    SPLADE --> F
    F --> R[Cross-encoder reranker\ntop-k]
    R --> A[Ranked passages]
    A --> E[Eval harness\nnDCG / Recall / MRR / MAP]
```

**Why hybrid?** Lexical retrieval nails exact terms and rare tokens; dense retrieval captures
paraphrase and semantics; SPLADE learns term expansion. They fail on different queries, so
fusing them beats any single retriever. RRF fuses by *rank* (not score), so heterogeneous
scorers combine without fragile score normalization. The cross-encoder then does the expensive,
accurate query–document scoring on just the top candidates.

## Results

Measured on this machine (CPU), reproducible via `hybridir run configs/<dataset>.yaml`.

Full 3-way ablation on SciFact (bm25 + dense + SPLADE, fused with RRF, then reranked):

| Dataset | Retriever | nDCG@10 | Recall@100 | MRR@10 |
|---------|-----------|:-------:|:----------:|:------:|
| SciFact | BM25 only | 0.662 | 0.876 | 0.631 |
| SciFact | Dense only | 0.645 | 0.925 | 0.605 |
| SciFact | SPLADE only | 0.702 | 0.932 | 0.670 |
| SciFact | Hybrid (RRF, 3-way) | **0.704** | **0.962** | **0.671** |
| SciFact | Hybrid + rerank | 0.686 | **0.962** | 0.657 |

_Bold marks the best in each column; the ablation — not any single number — is the point._

**Sanity check:** the BM25 row reproduces the published BEIR/SciFact baseline (nDCG@10 ≈ 0.665), confirming the retrieval and metrics implementation is correct (300 queries, 5,183 docs).

**SPLADE is the strongest single retriever** (nDCG@10 0.702) — learned sparse expansion beats both plain BM25 and the dense bi-encoder here, closing the vocabulary gap while keeping lexical precision.

**Hybrid still wins.** RRF fusion of all three edges out even SPLADE alone on every metric (nDCG@10 0.704, Recall@100 0.962, MRR@10 0.671). The retrievers fail on different queries, so fusing them recovers the best of each — the entire case for hybrid retrieval.

**Reranking is not a free win -- and the harness shows it.** A cross-encoder trained on MS MARCO (web search) *lowers* every metric when it reranks this already-strong, in-domain fusion of scientific claims (nDCG@10 0.704 → 0.686, MRR@10 0.671 → 0.657). Recall@100 is unchanged by construction: reranking only reorders the candidate set, it cannot add to it. The lesson is the point of building the eval harness — a reranker helps a weak base but can *hurt* a strong one under domain mismatch, so you measure per dataset instead of assuming. (On an in-domain web-search benchmark the cross-encoder typically gains a lot; here the honest move is to leave it off.)

## Quickstart

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,models]"

hybridir eval-demo                 # metrics harness on a synthetic example (no data/models)
hybridir download scifact          # fetch a BEIR dataset
hybridir run configs/scifact.yaml  # full 3-way hybrid + cross-encoder rerank
hybridir bench configs/scifact.yaml # per-retriever ablation table
```

**Optional LLM features** (install `.[llm]` and set an LLM API key). Flip `transforms.hyde`
or `transforms.rewrite` in the config to expand queries before retrieval, and pass
`--judge-k 10` to `run` for an LLM-judged precision@k — a second opinion on relevance that
catches good results the sparse qrels never labelled. All three are flag-gated, so the core
pipeline stays fully offline.

## Project layout

```
src/hybridir/
  datasets/    BEIR loader + downloader (corpus/queries/qrels)
  retrievers/  Retriever protocol + BM25 / dense / SPLADE backends
  fusion/      reciprocal rank fusion
  rerank/      cross-encoder reranking
  transforms/  HyDE + LLM query rewriting (flagged)
  eval/        nDCG / Recall / MRR / MAP metrics + LLM-as-judge
  llm.py       minimal LLMClient seam (Anthropic default + FakeLLM)
  config.py    typed pipeline config
  cli.py       command line
tests/         unit tests (metrics + fusion verified against hand computations)
configs/       reproducible pipeline definitions
```

## Roadmap

- [x] Packaging, CI, IR metrics, reciprocal rank fusion, BEIR loader
- [x] BM25 backend (bm25s) + end-to-end eval on SciFact
- [x] Dense bi-encoder backend (exact search; ANN is a swap-in for scale)
- [x] SPLADE learned-sparse backend (strongest single retriever on SciFact)
- [x] Cross-encoder reranking
- [x] HyDE + query rewriting + LLM-as-judge
- [x] Full ablation + measured results table
- [x] Dockerfile + architecture write-up

## Docker

```bash
docker build -t hybridir .                          # light core image (BM25 + eval)
docker run --rm hybridir eval-demo                  # metrics harness, no data/models

docker build --build-arg EXTRAS=".[models]" -t hybridir-models .   # + dense/SPLADE/rerank
```

The core image stays small (no torch); build with `EXTRAS=".[models]"` for the neural stages.

## License

MIT © AceF89. Built as a portfolio project to demonstrate production-grade retrieval and
evaluation. Framework/model choices current as of November 2026.
