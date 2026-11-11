"""Information-retrieval metrics: nDCG, Recall, MRR, MAP, Precision.

Conventions (BEIR-style):
    qrels : {query_id: {doc_id: relevance_grade}}   grade > 0 means relevant
    run   : {query_id: {doc_id: score}}             higher score = more relevant

All metrics average over the queries present in ``run`` that also have judgments
in ``qrels``. Ties are broken by doc_id so results are fully deterministic.
"""

from __future__ import annotations

import math

Qrels = dict[str, dict[str, int]]
Run = dict[str, dict[str, float]]


def _ranked(docs: dict[str, float]) -> list[str]:
    return [d for d, _ in sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))]


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _dcg(gains: list[int], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(qrels: Qrels, run: Run, k: int) -> float:
    out: list[float] = []
    for qid, docs in run.items():
        gold = qrels.get(qid)
        if not gold:
            continue
        gains = [gold.get(d, 0) for d in _ranked(docs)]
        idcg = _dcg(sorted(gold.values(), reverse=True), k)
        out.append(_dcg(gains, k) / idcg if idcg > 0 else 0.0)
    return _mean(out)


def recall_at_k(qrels: Qrels, run: Run, k: int) -> float:
    out: list[float] = []
    for qid, docs in run.items():
        gold = {d for d, r in qrels.get(qid, {}).items() if r > 0}
        if not gold:
            continue
        topk = set(_ranked(docs)[:k])
        out.append(len(gold & topk) / len(gold))
    return _mean(out)


def precision_at_k(qrels: Qrels, run: Run, k: int) -> float:
    out: list[float] = []
    for qid, docs in run.items():
        gold = {d for d, r in qrels.get(qid, {}).items() if r > 0}
        if not gold:
            continue
        topk = _ranked(docs)[:k]
        out.append(sum(1 for d in topk if d in gold) / k)
    return _mean(out)


def mrr_at_k(qrels: Qrels, run: Run, k: int) -> float:
    out: list[float] = []
    for qid, docs in run.items():
        gold = {d for d, r in qrels.get(qid, {}).items() if r > 0}
        if not gold:
            continue
        rr = 0.0
        for i, d in enumerate(_ranked(docs)[:k], start=1):
            if d in gold:
                rr = 1.0 / i
                break
        out.append(rr)
    return _mean(out)


def _average_precision(gold: set[str], ranked: list[str]) -> float:
    if not gold:
        return 0.0
    hits = 0
    acc = 0.0
    for i, d in enumerate(ranked, start=1):
        if d in gold:
            hits += 1
            acc += hits / i
    return acc / len(gold)


def map_score(qrels: Qrels, run: Run) -> float:
    out: list[float] = []
    for qid, docs in run.items():
        gold = {d for d, r in qrels.get(qid, {}).items() if r > 0}
        if not gold:
            continue
        out.append(_average_precision(gold, _ranked(docs)))
    return _mean(out)


def evaluate(qrels: Qrels, run: Run, metrics: list[str]) -> dict[str, float]:
    """Compute a list of metric specs like ['ndcg@10', 'recall@100', 'mrr@10', 'map']."""
    results: dict[str, float] = {}
    for spec in metrics:
        name, _, kstr = spec.lower().partition("@")
        k = int(kstr) if kstr else 10
        if name == "ndcg":
            results[spec] = ndcg_at_k(qrels, run, k)
        elif name == "recall":
            results[spec] = recall_at_k(qrels, run, k)
        elif name in ("precision", "p"):
            results[spec] = precision_at_k(qrels, run, k)
        elif name == "mrr":
            results[spec] = mrr_at_k(qrels, run, k)
        elif name == "map":
            results[spec] = map_score(qrels, run)
        else:
            raise ValueError(f"unknown metric: {spec}")
    return results
