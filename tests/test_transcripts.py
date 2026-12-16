from call_insights import transcripts
from call_insights.schema import INTENTS


def test_generation_is_reproducible():
    a = [c.call_id for c, _ in transcripts.generate(20)]
    b = [c.call_id for c, _ in transcripts.generate(20)]
    assert a == b


def test_every_intent_appears_and_calls_have_both_speakers():
    calls = transcripts.generate(200)

    assert {intent for _, intent in calls} == set(INTENTS)
    for call, _ in calls:
        speakers = {t["speaker"] for t in call.transcript}
        assert speakers == {"bot", "customer"}
