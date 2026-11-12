"""Transforms are pure wiring around an LLM, so FakeLLM tests them with no network."""
from hybridir.config import PipelineConfig
from hybridir.llm import FakeLLM
from hybridir.pipeline import _apply_transforms
from hybridir.transforms.query import hyde_expand, rewrite_queries


def test_apply_transforms_is_a_noop_when_disabled():
    # no transform flags -> queries pass through untouched, no LLM client built
    cfg = PipelineConfig(dataset="x")
    queries = {"q1": "hello"}
    assert _apply_transforms(cfg, queries) is queries


def test_rewrite_appends_llm_output_by_default():
    llm = FakeLLM(reply="covid vaccine efficacy immunization")
    out = rewrite_queries(llm, {"q1": "does the shot work"})
    assert out["q1"] == "does the shot work covid vaccine efficacy immunization"
    assert llm.calls == ["does the shot work"]  # the query was sent to the model


def test_rewrite_can_replace_instead_of_append():
    llm = FakeLLM(reply="rewritten")
    out = rewrite_queries(llm, {"q1": "orig"}, keep_original=False)
    assert out["q1"] == "rewritten"


def test_hyde_prepends_original_then_hypothetical_passage():
    llm = FakeLLM(reply="A hypothetical passage answering the query.")
    out = hyde_expand(llm, {"q1": "what causes tides"})
    assert out["q1"] == "what causes tides A hypothetical passage answering the query."


def test_hyde_falls_back_to_query_when_llm_returns_empty():
    llm = FakeLLM(reply="")
    out = hyde_expand(llm, {"q1": "fallback"}, keep_original=False)
    assert out["q1"] == "fallback"
