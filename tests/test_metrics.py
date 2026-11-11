from hybridir.eval import evaluate
from hybridir.eval.metrics import (
    map_score,
    mrr_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

QRELS = {"q1": {"a": 1, "b": 1, "c": 1}}
RUN = {"q1": {"a": 3.0, "x": 2.0, "b": 1.0, "y": 0.5}}  # ranked: a, x, b, y


def test_recall_at_2():
    assert recall_at_k(QRELS, RUN, 2) == 1 / 3  # only 'a' of {a,b,c} in top-2


def test_precision_at_2():
    assert precision_at_k(QRELS, RUN, 2) == 0.5  # 1 relevant of 2


def test_mrr():
    assert mrr_at_k(QRELS, RUN, 10) == 1.0  # first relevant at rank 1


def test_ndcg_at_3():
    # gains ranked = [1,0,1]; dcg=1+0.5=1.5 ; idcg=1+0.6309+0.5=2.1309
    assert abs(ndcg_at_k(QRELS, RUN, 3) - 0.70392) < 1e-4


def test_map():
    # relevant a@1 and b@3 -> AP = (1/1 + 2/3) / 3
    assert abs(map_score(QRELS, RUN) - (1 + 2 / 3) / 3) < 1e-9


def test_evaluate_dispatch():
    res = evaluate(QRELS, RUN, ["ndcg@3", "recall@2", "map"])
    assert set(res) == {"ndcg@3", "recall@2", "map"}
