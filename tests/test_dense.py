import pytest


@pytest.mark.heavy  # downloads a sentence-transformers model; skipped in CI
def test_dense_matches_semantically_without_shared_words():
    from hybridir.retrievers.dense import DenseRetriever

    corpus = {
        "d1": {"title": "", "text": "a feline naps on a woven rug"},
        "d2": {"title": "", "text": "the quarterly revenue report for shareholders"},
    }
    r = DenseRetriever()
    r.index(corpus)
    run = r.search({"q": "a cat sleeping on a mat"}, top_k=2)
    top = max(run["q"].items(), key=lambda kv: kv[1])[0]
    assert top == "d1"  # semantic match despite zero shared terms
