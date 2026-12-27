"""Unit tests for Persian QA answer-level metrics."""

import pytest

from persian_rag.eval.qa_metrics import exact_match, is_abstention, token_f1


def test_exact_match_normalizes_arabic_variants_and_digits() -> None:
    assert exact_match("كتاب سال ۱۴۰۳!", ["کتاب سال 1403"]) == 1.0
    assert exact_match("تهران", ["شیراز"]) == 0.0


def test_token_f1_partial_overlap() -> None:
    score = token_f1("پایتخت ایران شهر تهران است", ["شمال شهر تهران"])
    # Shared token: "تهران", "شهر" (2); pred=5, gold=3 -> 2*(2/5)*(2/3)/(2/5+2/3) = 0.5.
    assert score == pytest.approx(0.5)
    assert token_f1("پاسخ نامرتبط", ["تهران"]) == 0.0


def test_is_abstention_detects_persian_markers() -> None:
    assert is_abstention("نمی‌دانم.") is True
    assert is_abstention("نمی دانم، اطلاعاتی در متن وجود ندارد.") is True
    assert is_abstention("شمال شهر لندن") is False
