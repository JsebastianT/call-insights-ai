"""Generate realistic voicebot call transcripts (seeded, reproducible).

Usage: python -m call_insights.transcripts --calls 400 --out data/transcripts.jsonl
"""

from __future__ import annotations

import argparse
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from call_insights.schema import Call

OPENINGS = [
    "Thanks for calling. How can I help you today?",
    "Hi, you're speaking with the virtual assistant. What can I do for you?",
]

# intent: (customer openers, follow-ups, chance the bot resolves it)
SCRIPTS: dict[str, tuple[list[str], list[str], float]] = {
    "double_charge": (
        ["I was charged twice for the same order.", "There are two identical charges on my card.",
         "You took the money two times this month."],
        ["I need one of them refunded right now.", "This is the second time it happens."],
        0.55,
    ),
    "payment_failed": (
        ["My card keeps getting declined when I try to pay.", "The payment won't go through.",
         "I can't pay my bill, the site gives me an error."],
        ["I already checked my bank and the card is fine.", "Can I pay another way?"],
        0.8,
    ),
    "late_delivery": (
        ["My package was supposed to arrive three days ago.", "Where is my order? It's late.",
         "The tracking hasn't moved in a week."],
        ["I needed it for a birthday.", "Can you tell me when it will get here?"],
        0.7,
    ),
    "refund_request": (
        ["I want to return this item and get my money back.", "How do I get a refund?",
         "The product arrived broken and I want a refund."],
        ["I'd prefer the money back, not store credit.", "How long does the refund take?"],
        0.65,
    ),
    "service_outage": (
        ["My internet has been down since this morning.", "The service isn't working at all.",
         "I have no connection and I work from home."],
        ["I already restarted the router twice.", "Is there an outage in my area?"],
        0.35,
    ),
    "plan_upgrade": (
        ["I'd like to upgrade to a faster plan.", "What plans do you have with more data?",
         "I want to add another line to my account."],
        ["What would the new monthly price be?", "Can it start today?"],
        0.85,
    ),
    "cancellation": (
        ["I want to cancel my subscription.", "Please close my account.",
         "I'm switching to another company, cancel everything."],
        ["Your prices went up again.", "I've had too many problems lately."],
        0.2,
    ),
}  # fmt: skip

BOT_RESOLVE = "I've taken care of that for you. Is there anything else I can help with?"
BOT_ESCALATE = "I'm transferring you to a specialist who can help with this."
CUSTOMER_HAPPY = ["Great, thank you so much.", "Perfect, that's all I needed."]
CUSTOMER_ANGRY = ["This is really frustrating.", "I've been waiting forever, this is ridiculous."]


def make_call(rng: random.Random, started_at: datetime) -> tuple[Call, str]:
    intent = rng.choice(list(SCRIPTS))
    openers, followups, resolve_rate = SCRIPTS[intent]
    turns = [
        {"speaker": "bot", "text": rng.choice(OPENINGS)},
        {"speaker": "customer", "text": rng.choice(openers)},
        {"speaker": "bot", "text": "I'm sorry about that. Let me look into it."},
        {"speaker": "customer", "text": rng.choice(followups)},
    ]
    if rng.random() < resolve_rate:
        turns += [{"speaker": "bot", "text": BOT_RESOLVE},
                  {"speaker": "customer", "text": rng.choice(CUSTOMER_HAPPY)}]  # fmt: skip
    else:
        turns += [{"speaker": "customer", "text": rng.choice(CUSTOMER_ANGRY)},
                  {"speaker": "bot", "text": BOT_ESCALATE}]  # fmt: skip
    call_id = str(uuid.UUID(int=rng.getrandbits(128), version=4))
    return Call(call_id=call_id, started_at=started_at.isoformat(), transcript=turns), intent


def generate(n: int, seed: int = 11) -> list[tuple[Call, str]]:
    rng = random.Random(seed)
    start = datetime(2026, 12, 1, 8, 0)
    return [make_call(rng, start + timedelta(minutes=7 * i)) for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate call transcripts")
    parser.add_argument("--calls", type=int, default=400)
    parser.add_argument("--out", type=Path, default=Path("data/transcripts.jsonl"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for call, _ in generate(args.calls):
            f.write(call.model_dump_json() + "\n")
    print(f"Wrote {args.calls} calls to {args.out}")


if __name__ == "__main__":
    main()
