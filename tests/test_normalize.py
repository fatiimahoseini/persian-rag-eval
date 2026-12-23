"""Unit tests for Persian text normalization."""

from persian_rag.rag.normalize import normalize_text


def test_unifies_arabic_yeh_and_kaf() -> None:
    assert normalize_text("كتاب عربي") == "کتاب عربی"
    assert normalize_text("على") == "علی"


def test_converts_persian_and_arabic_digits() -> None:
    assert normalize_text("سال ۱۴۰۳ و ١٩٩٠") == "سال 1403 و 1990"


def test_strips_diacritics_and_tatweel() -> None:
    assert normalize_text("مُحَمَّد و کـــتاب") == "محمد و کتاب"


def test_preserves_valid_zwnj_and_cleans_redundant_ones() -> None:
    assert normalize_text("می\u200c\u200cشود") == "می\u200cشود"
    assert normalize_text("\u200cسلام \u200cدنیا\u200c") == "سلام دنیا"


def test_keeps_alef_madda_distinct() -> None:
    assert normalize_text("آب و ابر") == "آب و ابر"
    # Decomposed Alef + combining madda above (seen in PQuAD) should compose to آ.
    assert normalize_text("ا\u0653رسنال") == "آرسنال"


def test_collapses_whitespace_and_handles_empty() -> None:
    assert normalize_text("  سلام   \n\t  خوبی  ") == "سلام خوبی"
    assert normalize_text("") == ""
