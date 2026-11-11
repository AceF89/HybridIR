import pytest

from hybridir.retrievers.bm25 import BM25Retriever

CORPUS = {
    "d1": {"title": "", "text": "the cat sat on the mat"},
    "d2": {"title": "", "text": "a dog barked loudly in the yard"},
    "d3": {"title": "", "text": "cats and dogs are common household pets"},
}


def test_search_before_index_raises():
    with pytest.raises(RuntimeError):
        BM25Retriever().search({"q": "cat"})


def test_bm25_scores_term_match_highest():
    r = BM25Retriever()
    r.index(CORPUS)
    run = r.search({"q1": "cat mat"}, top_k=3)
    assert set(run["q1"]) <= set(CORPUS)
    # the doc containing both query terms outscores the dog-only doc
    assert run["q1"]["d1"] > run["q1"]["d2"]
    top = max(run["q1"].items(), key=lambda kv: kv[1])[0]
    assert top == "d1"
