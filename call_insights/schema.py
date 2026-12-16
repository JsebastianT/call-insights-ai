"""The structured insight extracted from each call."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "double_charge",
    "payment_failed",
    "late_delivery",
    "refund_request",
    "service_outage",
    "plan_upgrade",
    "cancellation",
]
Resolution = Literal["resolved_by_bot", "escalated", "unresolved"]

INTENTS: tuple[str, ...] = Intent.__args__  # type: ignore[attr-defined]


class Call(BaseModel):
    call_id: str
    started_at: str
    transcript: list[dict[str, str]]  # [{"speaker": "bot" | "customer", "text": "..."}]

    def customer_text(self) -> str:
        return " ".join(t["text"] for t in self.transcript if t["speaker"] == "customer")

    def as_text(self) -> str:
        return "\n".join(f"{t['speaker'].upper()}: {t['text']}" for t in self.transcript)


class CallInsight(BaseModel):
    intent: Intent
    sentiment: float = Field(ge=-1, le=1, description="-1 very negative, 1 very positive")
    resolution: Resolution
    summary: str = Field(max_length=300)
    pain_point: str = Field(max_length=120, description="The customer's main problem, a few words")
