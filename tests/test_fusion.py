from hybridir.fusion import reciprocal_rank_fusion


def _order(fused, qid):
    return [d for d, _ in sorted(fused[qid].items(), key=lambda kv: (-kv[1], kv[0]))]


def test_rrf_combines_ranks():
    run1 = {"q": {"a": 0.9, "b": 0.8, "c": 0.7}}  # a,b,c
    run2 = {"q": {"b": 0.9, "c": 0.8, "a": 0.1}}  # b,c,a
    fused = reciprocal_rank_fusion([run1, run2], k=60)
    # b appears high in both -> wins; a is 1st+3rd, c is 3rd+2nd
    assert _order(fused, "q") == ["b", "a", "c"]


def test_rrf_empty():
    assert reciprocal_rank_fusion([]) == {}
