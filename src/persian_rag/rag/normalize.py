"""Persian text normalization utilities for consistent retrieval and evaluation."""

from __future__ import annotations

import re
import unicodedata

# Map Arabic variants and non-standard glyphs to canonical Persian characters.
_CHAR_MAP = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic Yeh (ي) -> Persian Yeh (ی)
        "\u0649": "\u06cc",  # Alef Maksura (ى) -> Persian Yeh (ی)
        "\u0643": "\u06a9",  # Arabic Kaf (ك) -> Persian Kaf (ک)
        "\u06c0": "\u0647\u200c\u06cc",  # Heh with Yeh above (ۀ) -> ه‌ی
        "\u0629": "\u0647",  # Teh Marbuta (ة) -> Heh (ه)
        "\u0623": "\u0627",  # Alef with Hamza above (أ) -> Alef (ا)
        "\u0625": "\u0627",  # Alef with Hamza below (إ) -> Alef (ا)
        "\u200b": "",  # Zero-width space -> remove
        "\ufeff": "",  # BOM -> remove
        # Persian digits -> ASCII digits
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        # Arabic-Indic digits -> ASCII digits
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)

# Arabic/Persian diacritics (harakat, tanwin, shadda, sukun, tatweel).
_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")

# Collapse multiple ZWNJs into one, and strip ZWNJs adjacent to whitespace.
_MULTI_ZWNJ_RE = re.compile(r"\u200c{2,}")
_EDGE_ZWNJ_RE = re.compile(r"(?:(?<=\s)\u200c+|\u200c+(?=\s)|^\u200c+|\u200c+$)")

# Collapse any sequence of whitespace (spaces, tabs, newlines) into a single space.
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normalize Persian text for indexing, retrieval, and answer comparison.

    Unifies Arabic/Persian Yeh and Kaf, strips diacritics and tatweel, converts
    Persian/Arabic digits to ASCII, cleans redundant ZWNJ characters while
    preserving valid intra-word half-spaces, and collapses whitespace.
    """
    if not text:
        return ""

    # NFKC decomposes presentation forms (e.g., ligatures) into standard code points.
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS_RE.sub("", text)
    text = text.translate(_CHAR_MAP)
    text = _MULTI_ZWNJ_RE.sub("\u200c", text)
    text = _EDGE_ZWNJ_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text
