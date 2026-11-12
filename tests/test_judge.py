"""The LLM judge is pure aggregation over yes/no calls, so a scripted fake tests it."""
from hybridir.eval.judge import judge_run


class ScriptedLLM:
    """Says YES iff the passage contains the marker token -- drives both branches."""

    def complete(self, prompt: str, *, system=None, max_tokens: int = 512) -> str:
        return "YES" if "pomegranate" in prompt.lower() else "NO"


def test_judge_computes_fraction_relevant_at_k():
    corpus = {
        "d1": {"title": "", "text": "a pomegranate document"},
        "d2": {"title": "", "text": "an off-topic document"},
        "d3": {"title": "", "text": "another pomegranate one"},
    }
    run = {"q1": {"d1": 3.0, "d2": 2.0, "d3": 1.0}}
    out = judge_run(ScriptedLLM(), corpus, {"q1": "q"}, run, k=3)
    assert out.per_query["q1"] == 2 / 3  # d1 and d3 judged relevant, d2 not
    assert out.mean == 2 / 3


def test_judge_handles_missing_query_run():
    out = judge_run(ScriptedLLM(), {}, {"q1": "q"}, {}, k=5)
    assert out.per_query["q1"] == 0.0
    assert out.mean == 0.0
