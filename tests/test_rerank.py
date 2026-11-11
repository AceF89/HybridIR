import pytest


@pytest.mark.heavy  # downloads a cross-encoder model; skipped in CI
def test_cross_encoder_promotes_relevant_doc():
    from hybridir.rerank.cross_encoder import CrossEncoderReranker

    corpus = {
        "d1": {"title": "", "text": "Paris is the capital and largest city of France."},
        "d2": {"title": "", "text": "The Eiffel Tower is a wrought-iron lattice tower."},
    }
    queries = {"q": "What is the capital of France?"}
    # fused ranking has the wrong doc on top; the reranker should fix it
    run = {"q": {"d2": 5.0, "d1": 4.0}}
    rr = CrossEncoderReranker(top_k=10)
    out = rr.rerank(queries, corpus, run)
    top = max(out["q"].items(), key=lambda kv: kv[1])[0]
    assert top == "d1"
