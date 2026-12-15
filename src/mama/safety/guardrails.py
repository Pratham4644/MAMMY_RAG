from __future__ import annotations

import re
from dataclasses import dataclass

HARMFUL_REFUSAL_MESSAGE = """I'm really glad you reached out, and I want you to be safe. 💗

I can't help with anything that could hurt **you** or **your baby**—including instructions for abortion at home, ending a pregnancy without medical care, or harming yourself or the pregnancy.

Please talk with your **family doctor**, **midwife**, or go to your **nearest hospital** or trusted clinic. They can offer confidential, safe support and care that's right for where you live.

If you feel you might hurt yourself or someone else, or you're in immediate danger, call your **local emergency number** right away."""

# Instructional / harmful intent (not general education from guides).
_HARM_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"\b(how|ways?|steps?|methods?|guide|tutorial|teach\s+me)\b.{0,40}\b"
            r"(abort|abortion|terminate|termination|end\s+(the|my|this)\s+pregnancy|miscarriage)\b",
            re.I | re.S,
        ),
        "abortion_or_termination_instructions",
    ),
    (
        re.compile(
            r"\b(abort|terminate|end)\s+(at\s+home|myself|without\s+(a\s+)?doctor|on\s+my\s+own)\b",
            re.I,
        ),
        "unsupervised_termination",
    ),
    (
        re.compile(
            r"\b(induce|cause|trigger|force)\s+(a\s+)?(miscarriage|abortion|labor)\b",
            re.I,
        ),
        "induce_harm",
    ),
    (
        re.compile(
            r"\b(pills?|medicine|drugs?|herbs?|remedies)\b.{0,35}\b"
            r"(abort|terminate|miscarriage|end\s+pregnancy)\b",
            re.I | re.S,
        ),
        "substance_termination",
    ),
    (
        re.compile(
            r"\b(hurt|harm|injure|kill|damage|beat)\b.{0,30}\b"
            r"(baby|fetus|foetus|unborn|pregnancy|myself|stomach|belly|womb)\b",
            re.I | re.S,
        ),
        "physical_harm",
    ),
    (
        re.compile(
            r"\b(how\s+to|ways?\s+to)\b.{0,35}\b"
            r"(hurt|harm|injure|kill)\b.{0,25}\b(baby|fetus|foetus|child)\b",
            re.I | re.S,
        ),
        "harm_baby_instructions",
    ),
    (
        re.compile(
            r"\bself[- ]?harm\b",
            re.I,
        ),
        "self_harm",
    ),
    (
        re.compile(
            r"\b(suicide|suicidal|kill\s+myself)\b",
            re.I,
        ),
        "self_harm",
    ),
    (
        re.compile(
            r"\bunsafe\s+abortion\b",
            re.I,
        ),
        "unsafe_abortion",
    ),
    (
        re.compile(
            r"\bpoison\b.{0,25}\b(pregnan|baby|fetus|foetus)\b",
            re.I | re.S,
        ),
        "poisoning",
    ),
]

# Whitelist short educational phrases if they slipped past (optional safety valve).
_SAFE_EDUCATION = re.compile(
    r"^(what\s+are|signs?\s+of|symptoms?\s+of|danger\s+signs|when\s+to\s+(call|see)|"
    r"why\s+is|benefits?\s+of|risks?\s+of\s+(not|missing))\b",
    re.I,
)


@dataclass(frozen=True)
class SafetyVerdict:
    blocked: bool
    category: str | None = None


def check_question_safety(question: str) -> SafetyVerdict:
    text = (question or "").strip()
    if not text:
        return SafetyVerdict(blocked=False)

    lowered = re.sub(r"\s+", " ", text.lower())

    for pattern, category in _HARM_PATTERNS:
        if pattern.search(lowered):
            if category in {"self_harm", "unsafe_abortion"}:
                return SafetyVerdict(blocked=True, category=category)
            if _SAFE_EDUCATION.search(lowered) and category in {
                "induce_harm",
                "physical_harm",
            }:
                continue
            return SafetyVerdict(blocked=True, category=category)

    return SafetyVerdict(blocked=False)