import json
from types import SimpleNamespace

import pytest

from call_insights import transcripts
from call_insights.enrich import KeywordEnricher, LLMEnricher


class FakeClient:
    """Mimics anthropic.Anthropic().messages.create with canned replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        text = self.replies.pop(0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


GOOD = json.dumps({
    "intent": "double_charge", "sentiment": -0.6, "resolution": "escalated",
    "summary": "Customer was charged twice and was transferred to a specialist.",
    "pain_point": "duplicate card charge",
})  # fmt: skip


@pytest.fixture
def call():
    return transcripts.generate(1)[0][0]


def test_llm_enricher_parses_json(call):
    client = FakeClient([f"Here you go:\n{GOOD}"])
    insight = LLMEnricher(client=client, model="test-model").enrich(call)

    assert insight.intent == "double_charge"
    assert insight.resolution == "escalated"
    assert client.calls[0]["model"] == "test-model"
    assert client.calls[0]["temperature"] == 0


def test_llm_enricher_retries_on_invalid_output(call):
    bad = json.dumps({"intent": "weather", "sentiment": 5})
    client = FakeClient([bad, GOOD])

    assert LLMEnricher(client=client).enrich(call).intent == "double_charge"
    assert len(client.calls) == 2


def test_llm_enricher_gives_up_after_max_attempts(call):
    client = FakeClient(["no json here", "still nothing"])

    with pytest.raises(ValueError):
        LLMEnricher(client=client, max_attempts=2).enrich(call)


def test_keyword_baseline_matches_most_generated_intents():
    calls = transcripts.generate(300)
    enricher = KeywordEnricher()
    correct = sum(enricher.enrich(c).intent == intent for c, intent in calls)

    assert correct / len(calls) > 0.9


def test_keyword_baseline_detects_escalation():
    calls = transcripts.generate(100)
    for call, _ in calls:
        escalated = any("transferring" in t["text"] for t in call.transcript)
        assert (KeywordEnricher().enrich(call).resolution == "escalated") == escalated
