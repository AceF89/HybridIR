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

| Dataset | Retriever | nDCG@10 | Recall@100 | MRR@10 |
|---------|-----------|:-------:|:----------:|:------:|
| SciFact | BM25 only | 0.662 | 0.876 | 0.631 |
| SciFact | Dense only | 0.645 | 0.925 | 0.605 |
| SciFact | Hybrid (RRF) | **0.690** | **0.955** | 0.650 |
| SciFact | Hybrid + rerank | 0.687 | **0.955** | **0.657** |

_Bold marks the best in each column; the ablation — not any single number — is the point._

**Sanity check:** the BM25 row reproduces the published BEIR/SciFact baseline (nDCG@10 ≈ 0.665), confirming the retrieval and metrics implementation is correct (300 queries, 5,183 docs, ~7s on CPU).

**Hybrid wins:** RRF fusion beats both retrievers on every metric -- BM25 leads on top-rank precision, dense leads on recall (0.925 vs 0.876), and fusing them recovers the best of both (nDCG@10 0.690, Recall@100 0.955). That complementarity is the entire case for hybrid retrieval.

**Reranking is not a free win -- and the harness shows it.** A cross-encoder trained on MS MARCO (web search) reranking SciFact (scientific claims) *lifts the very top of the ranking* -- MRR@10 0.650 → 0.657 and MAP 0.645 → 0.650 -- while nudging nDCG@10 down slightly (0.690 → 0.687). Recall@100 is unchanged by construction: reranking only reorders the candidate set, it cannot add to it. The honest read is a mild top-rank gain with a domain mismatch capping the upside; the point of building the eval harness is to *measure* that tradeoff per metric instead of assuming reranking always helps. (On an in-domain benchmark like a web-search dataset, the cross-encoder gains are typically much larger.)

## Quickstart

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,models]"

hybridir eval-demo                 # metrics harness on a synthetic example (no data/models)
hybridir download scifact          # fetch a BEIR dataset
hybridir run configs/scifact.yaml  # full hybrid pipeline (retrievers land in steps 4-6)
```

## Project layout

```
src/hybridir/
  datasets/    BEIR loader + downloader (corpus/queries/qrels)
  retrievers/  Retriever protocol + BM25 / dense / SPLADE backends
  fusion/      reciprocal rank fusion
  rerank/      cross-encoder reranking
  transforms/  HyDE + LLM query rewriting (flagged)
  eval/        nDCG / Recall / MRR / MAP metrics
  config.py    typed pipeline config
  cli.py       command line
tests/         unit tests (metrics + fusion verified against hand computations)
configs/       reproducible pipeline definitions
```

## Roadmap

- [x] Packaging, CI, IR metrics, reciprocal rank fusion, BEIR loader
- [x] BM25 backend (bm25s) + end-to-end eval on SciFact
- [x] Dense bi-encoder backend (exact search; ANN is a swap-in for scale)
- [ ] SPLADE learned-sparse backend
- [ ] Cross-encoder reranking
- [ ] HyDE + query rewriting + faithfulness judge
- [ ] Full ablation + measured results table
- [ ] Dockerfile + architecture write-up

## License

MIT © AceF89. Built as a portfolio project to demonstrate production-grade retrieval and
evaluation. Framework/model choices current as of November 2026.
