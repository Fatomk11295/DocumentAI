"""
language_utils.py
─────────────────
Language detection and Arabic text normalisation utilities.

Public API
──────────
    detect_language(text)  → "arabic" | "english" | "unknown"
    is_arabic(text)        → bool
    fix_arabic_text(text)  → str   (reshapes + fixes RTL bidi order)
"""

from __future__ import annotations

import re

# ── langdetect ────────────────────────────────────────────────────────────────
try:
    from langdetect import detect, LangDetectException
    _LANGDETECT_AVAILABLE = True
except ImportError:
    _LANGDETECT_AVAILABLE = False

# ── arabic-reshaper + python-bidi ─────────────────────────────────────────────
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    _ARABIC_LIBS_AVAILABLE = True
except ImportError:
    _ARABIC_LIBS_AVAILABLE = False

# Arabic Unicode block range
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")


def _arabic_char_ratio(text: str) -> float:
    """Return the fraction of characters that are Arabic script."""
    if not text:
        return 0.0
    arabic_chars = len(_ARABIC_RE.findall(text))
    total_chars  = len(text.replace(" ", "").replace("\n", ""))
    return arabic_chars / total_chars if total_chars else 0.0


def detect_language(text: str) -> str:
    """
    Detect the primary language of a text block.

    Strategy:
      1. Fast path — if ≥ 20 % of characters are Arabic script → "arabic"
      2. Fallback — use langdetect library for ambiguous cases
      3. Default → "english"

    Returns:
        "arabic", "english", or "unknown"
    """
    if not text or not text.strip():
        return "unknown"

    # Fast path: Arabic script character ratio
    if _arabic_char_ratio(text) >= 0.20:
        return "arabic"

    # Fallback: langdetect
    if _LANGDETECT_AVAILABLE:
        try:
            # Use first 2000 chars for speed
            lang_code = detect(text[:2000])
            if lang_code == "ar":
                return "arabic"
            return "english"
        except LangDetectException:
            pass

    return "english"


def is_arabic(text: str) -> bool:
    """Return True if the text is primarily Arabic."""
    return detect_language(text) == "arabic"


def fix_arabic_text(text: str) -> str:
    """
    Fix Arabic text extracted from PDFs.

    PDFs often store Arabic (RTL) text in visual/reversed order.
    This function:
      1. Reshapes Arabic letters (joins disconnected letter forms)
      2. Applies the Unicode Bidirectional Algorithm to restore reading order

    Returns the corrected text, or the original if libraries are unavailable.
    """
    if not _ARABIC_LIBS_AVAILABLE:
        return text
    try:
        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except Exception:
        return text
