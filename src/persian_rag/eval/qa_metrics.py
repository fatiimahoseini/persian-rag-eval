"""Answer-level evaluation metrics (Exact Match, Token F1, Abstention) for Persian QA."""

from __future__ import annotations

import re
from collections import Counter

from persian_rag.rag.normalize import normalize_text

_PUNCT_RE = re.compile(r"[^\w\u200c\s]+")
_ABSTENTION_MARKERS = (
    "نمی‌دانم",
    "نمی دانم",
    "نمیدانم",
    "پاسخ در متن",
    "در متن وجود ندارد",
    "در متن نیامده",
    "ذکر نشده",
)


def _qa_tokens(text: str) -> list[str]:
    cleaned = _PUNCT_RE.sub(" ", normalize_text(text))
    return [tok for tok in cleaned.split() if tok]


def exact_match(prediction: str, ground_truths: list[str]) -> float:
    """Return 1.0 if normalized prediction matches any gold answer, else 0.0."""
    pred_norm = " ".join(_qa_tokens(prediction))
    if not pred_norm or not ground_truths:
        return 0.0
    for truth in ground_truths:
        if pred_norm == " ".join(_qa_tokens(truth)):
            return 1.0
    return 0.0


def token_f1(prediction: str, ground_truths: list[str]) -> float:
    """Return max token-level F1 score against a list of gold answer strings."""
    pred_tokens = _qa_tokens(prediction)
    if not pred_tokens or not ground_truths:
        return 0.0

    best = 0.0
    for truth in ground_truths:
        gold_tokens = _qa_tokens(truth)
        if not gold_tokens:
            continue
        common = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
        if common == 0:
            continue
        precision = common / len(pred_tokens)
        recall = common / len(gold_tokens)
        f1 = (2 * precision * recall) / (precision + recall)
        best = max(best, f1)
    return best


def is_abstention(prediction: str) -> bool:
    """Detect whether the model abstained ('I don't know') instead of guessing."""
    norm = normalize_text(prediction)
    return any(marker in norm for marker in _ABSTENTION_MARKERS)
