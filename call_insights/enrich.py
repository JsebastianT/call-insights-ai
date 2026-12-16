"""Turn a raw transcript into a structured CallInsight.

Two interchangeable enrichers:
- LLMEnricher: asks Claude for the fields as JSON and validates the answer.
- KeywordEnricher: an offline rules baseline, used in tests and when no API key is set.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Protocol

from pydantic import ValidationError

from call_insights.schema import INTENTS, Call, CallInsight

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You analyze customer-service calls handled by a voicebot.
Return only a JSON object with these keys:
- "intent": one of {list(INTENTS)}
- "sentiment": number from -1 (very negative) to 1 (very positive), the customer's mood at the end
- "resolution": "resolved_by_bot", "escalated" (transferred to a human) or "unresolved"
- "summary": one sentence, at most 30 words
- "pain_point": the customer's main problem in at most 8 words"""


class Enricher(Protocol):
    def enrich(self, call: Call) -> CallInsight: ...


class LLMEnricher:
    def __init__(self, client=None, model: str | None = None, max_attempts: int = 2) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.getenv("LLM_MODEL", "claude-haiku-5-5")
        self.max_attempts = max_attempts

    def enrich(self, call: Call) -> CallInsight:
        last_error: Exception | None = None
        for _ in range(self.max_attempts):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=300,
                temperature=0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": call.as_text()}],
            )
            text = "".join(b.text for b in response.content if getattr(b, "type", "") == "text")
            try:
                return CallInsight.model_validate(_extract_json(text))
            except (ValueError, ValidationError) as exc:
                last_error = exc
                logger.warning("Invalid LLM output for %s, retrying: %s", call.call_id, exc)
        raise ValueError(f"LLM returned invalid output for call {call.call_id}") from last_error


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise ValueError("no JSON object in the response")
    return json.loads(match.group(0))


class KeywordEnricher:
    """Deterministic baseline: keyword rules for intent, word lists for sentiment."""

    KEYWORDS = {
        "double_charge": ["charged twice", "two identical charges", "two times"],
        "payment_failed": ["declined", "won't go through", "can't pay"],
        "late_delivery": ["package", "late", "tracking", "arrive"],
        "refund_request": ["refund", "money back", "return this"],
        "service_outage": ["internet", "not working", "no connection", "outage"],
        "plan_upgrade": ["upgrade", "plans", "add another line"],
        "cancellation": ["cancel", "close my account", "switching"],
    }
    POSITIVE = ["thank", "great", "perfect"]
    NEGATIVE = ["frustrating", "ridiculous", "forever", "problems", "broken", "need"]

    def enrich(self, call: Call) -> CallInsight:
        text = call.customer_text().lower()
        scores = {i: sum(k in text for k in kws) for i, kws in self.KEYWORDS.items()}
        intent = max(scores, key=scores.get)
        pos = sum(w in text for w in self.POSITIVE)
        neg = sum(w in text for w in self.NEGATIVE)
        sentiment = round(max(-1.0, min(1.0, 0.4 * pos - 0.35 * neg)), 2)
        escalated = any("transferring" in t["text"] for t in call.transcript)
        first = next(t["text"] for t in call.transcript if t["speaker"] == "customer")
        return CallInsight(
            intent=intent,
            sentiment=sentiment,
            resolution="escalated" if escalated else "resolved_by_bot",
            summary=f"Customer said: {first}"[:300],
            pain_point=intent.replace("_", " "),
        )


def get_enricher(name: str) -> Enricher:
    if name == "llm":
        return LLMEnricher()
    if name == "keyword":
        return KeywordEnricher()
    raise ValueError(f"unknown enricher '{name}'")
