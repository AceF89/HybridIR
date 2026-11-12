import pytest


@pytest.mark.heavy  # downloads a SPLADE (BERT-MLM) model; skipped in CI
def test_splade_ranks_topical_doc_via_term_expansion():
    from hybridir.retrievers.splade import SpladeRetriever

    corpus = {
        "d1": {"title": "", "text": "the physician prescribed medication for the illness"},
        "d2": {"title": "", "text": "the pitcher threw a fastball past the batter"},
    }
    r = SpladeRetriever()
    r.index(corpus)
    # "doctor"/"disease" are absent verbatim; SPLADE expands to them
    run = r.search({"q": "a doctor treating a patient's disease"}, top_k=2)
    top = max(run["q"].items(), key=lambda kv: kv[1])[0]
    assert top == "d1"
