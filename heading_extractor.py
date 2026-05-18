"""
heading_extractor.py
────────────────────
Detect headings from the font/style metadata produced by file_handler.py
and render a structured Table of Contents.

Design
──────
PDF headings are identified by a weighted scoring system across five signals:

    Signal                  Weight   Rationale
    ─────────────────────── ──────   ──────────────────────────────────────────
    Font larger than median   2      Strongest signal — editors increase size
                                     for headings above almost everything else
    Bold font                 2      Second strongest — headings are almost
                                     always bold in professionally typeset docs
    Short line (≤ 12 words)   1      Headings are concise by convention
    No terminal punctuation   1      Body sentences end with . ; : , — headings don't
    Title Case or ALL CAPS    1      Common casing convention for headings

    Threshold to classify as heading: score ≥ 4  (out of 7)

Heading LEVEL is assigned by how much larger the font is vs the body median:

    size_ratio = span_size / body_font_size

    ratio ≥ 2.0  → level 1   (document title / part heading)
    ratio ≥ 1.4  → level 2   (chapter / major section)
    ratio ≥ 1.15 → level 3   (sub-section)
    ratio ≥ 1.05 → level 4   (minor heading, mainly detected via bold+short)

DOCX headings use explicit style names ("Heading 1", "Title", etc.) which
are reliable enough that no scoring is needed.

Public API
──────────
    extract_headings_from_metadata(metadata, file_type) → list[HeadingDict]
    extract_headings(source)                            → list[HeadingDict]
    build_table_of_contents(headings)                   → str
    display_headings(headings)                          → None (prints)
"""

from __future__ import annotations

import re
from statistics import median
from typing import TypedDict
from language_utils import is_arabic


# ── TypedDict for a detected heading ─────────────────────────────────────────

class HeadingDict(TypedDict, total=False):
    level:           int    # 0=title, 1–4=section depth, 99=unknown
    text:            str    # heading text
    font_size:       float  # point size (PDF) or run size (DOCX)
    is_bold:         bool
    page:            int    # PDF only
    para_index:      int    # DOCX only
    score:           int    # heuristic score (PDF only)
    body_font_size:  float  # document median (PDF only)


# ── constants ─────────────────────────────────────────────────────────────────

# Minimum heuristic score to classify a PDF span as a heading (max is 7)
HEADING_SCORE_THRESHOLD = 4

# Font-size ratios that determine heading level depth
LEVEL_THRESHOLDS = [
    (2.00, 1),   # ≥ 2× body  → H1
    (1.40, 2),   # ≥ 1.4× body → H2
    (1.15, 3),   # ≥ 1.15×    → H3
    (1.05, 4),   # ≥ 1.05×    → H4
]

# DOCX style name → heading level mapping
DOCX_STYLE_LEVELS: dict[str, int] = {
    "title":    0,
    "subtitle": 0,
}


# ── heuristic helpers ─────────────────────────────────────────────────────────

def _size_level(font_size: float, body_size: float) -> int:
    """Map font-size ratio to a heading level (1–4)."""
    if body_size <= 0:
        return 3
    ratio = font_size / body_size
    for threshold, level in LEVEL_THRESHOLDS:
        if ratio >= threshold:
            return level
    return 4


# Regex patterns that identify numbered section headings
# e.g. "1."  "2.3."  "4.1.2."  "1.1.1.1."
_NUMBERED_HEADING_RE = re.compile(
    r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:\.(\d+))?[.\s]"
)


def _level_from_numbering(text: str) -> int | None:
    """
    Infer heading level from a numbering prefix.

    Returns 1–4 if a numbering pattern is found, else None.

      "1. Introduction"        → 1
      "2.3. Sub-section"       → 2
      "4.1.2. Detail"          → 3
      "1.1.1.1. Deep detail"   → 4
    """
    m = _NUMBERED_HEADING_RE.match(text.strip())
    if not m:
        return None
    # count how many groups matched
    depth = sum(1 for g in m.groups() if g is not None)
    return min(depth, 4)


def _score_span(
    text: str,
    font_size: float,
    is_bold: bool,
    body_font_size: float,
) -> int:
    """
    Score a single text span against the five heading heuristics.

    Returns an integer 0–7. Scores ≥ HEADING_SCORE_THRESHOLD are headings.

    Signals and weights:
        is_large   (weight 2) — font_size > body_font_size × 1.05
        is_bold    (weight 2) — bold font flag or bold font name
        is_short   (weight 1) — ≤ 12 words
        no_punct   (weight 1) — does not end with  . , ; : ! ?
        is_cased   (weight 1) — Title Case or ALL CAPS
                                (skipped for Arabic — no case concept)
    """
    is_large = font_size > body_font_size * 1.05
    is_short = len(text.split()) <= 12
    no_punct = bool(text) and text[-1] not in ".,:;!?"

    # Arabic has no case; award the point automatically so Arabic headings
    # aren't penalised for a feature that doesn't apply to their script.
    if is_arabic(text):
        is_cased = True
    else:
        is_cased = text.isupper() or _is_title_case(text)

    return (
        (2 if is_large else 0) +
        (2 if is_bold  else 0) +
        (1 if is_short else 0) +
        (1 if no_punct else 0) +
        (1 if is_cased else 0)
    )


def _is_title_case(text: str) -> bool:
    """
    True if the text is Title Cased.

    Standard str.istitle() is too strict — it fails on strings like
    "Machine Learning: A Survey" because of the colon.
    This version checks that ≥75% of meaningful words are capitalised.
    """
    stop = {"a", "an", "the", "and", "but", "or", "for", "nor",
            "on", "at", "to", "by", "in", "of", "up", "as", "is"}
    words = re.findall(r"[A-Za-z']+", text)
    if not words:
        return False
    caps_required = [w for i, w in enumerate(words)
                     if i == 0 or w.lower() not in stop]
    if not caps_required:
        return False
    capitalised = sum(1 for w in caps_required if w[0].isupper())
    return capitalised / len(caps_required) >= 0.75


# ─────────────────────────────────────────────
#  DOCX Heading Extraction
# ─────────────────────────────────────────────

# ─────────────────────────────────────────────
#  Core extraction — works from metadata dicts
# ─────────────────────────────────────────────

def extract_headings_from_metadata(
    metadata: list[dict],
    file_type: str,
) -> list[HeadingDict]:
    """
    Detect headings from the metadata produced by file_handler.handle_file().

    Args:
        metadata:  List of span/paragraph dicts (output of handle_file()).
        file_type: "pdf" or "docx".

    Returns:
        List of HeadingDict in document order (page/paragraph order preserved).
    """
    if file_type == "pdf":
        return _headings_from_pdf_metadata(metadata)
    elif file_type == "docx":
        return _headings_from_docx_metadata(metadata)
    else:
        raise ValueError(f"Unsupported file_type: '{file_type}'. Use 'pdf' or 'docx'.")


def _headings_from_pdf_metadata(spans: list[dict]) -> list[HeadingDict]:
    """
    Detect headings from PDF span metadata.

    The body_font_size (document median) is already embedded in every
    span dict by extract_pdf_with_metadata(), so no second pass is needed.

    Deduplication: identical text on the same page is collapsed to one
    entry (some PDFs emit the same heading span multiple times).
    """
    if not spans:
        return []

    # body_font_size was pre-computed as the median across the whole document
    body_size = next(
        (s["body_font_size"] for s in spans if "body_font_size" in s),
        median(s["font_size"] for s in spans if s.get("font_size", 0) > 0) or 12.0,
    )

    headings: list[HeadingDict] = []
    seen: set[tuple] = set()   # (page, normalised_text) dedup key

    # ── Pass 1: collect raw candidates ───────────────────────────────
    raw_candidates: list[HeadingDict] = []

    for span in spans:
        text      = span.get("text", "").strip()
        font_size = span.get("font_size", 0.0)
        is_bold   = span.get("is_bold", False)
        page      = span.get("page", 0)

        if not text or font_size <= 0:
            continue

        # ── Filter 1: skip single/double-character noise (e.g. "a", "g", "e")
        if len(text.replace(" ", "")) <= 2:
            continue

        # ── Filter 2: skip page-number watermarks like "933 | P" or "Page 5"
        if re.match(r"^\d+\s*\|\s*[Pp]$", text) or re.match(r"^[Pp]age\s+\d+$", text):
            continue

        score = _score_span(text, font_size, is_bold, body_size)
        if score < HEADING_SCORE_THRESHOLD:
            continue

        # Collapse duplicate spans (same text, same page)
        dedup_key = (page, re.sub(r"\s+", " ", text.lower()))
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        raw_candidates.append(HeadingDict(
            level          = _size_level(font_size, body_size),
            text           = text,
            font_size      = round(font_size, 2),
            is_bold        = is_bold,
            page           = page,
            score          = score,
            body_font_size = round(body_size, 2),
        ))

    # ── Pass 2: merge wrapped heading lines ──────────────────────────
    # When a heading is too long to fit on one line the PDF emits it as
    # two or more consecutive bold spans on the same page at the same
    # font size.  We join them back into one heading.
    merged: list[HeadingDict] = []
    for cand in raw_candidates:
        if (
            merged
            and merged[-1]["page"]      == cand["page"]
            and merged[-1]["font_size"] == cand["font_size"]
            and merged[-1]["is_bold"]   == cand["is_bold"]
        ):
            # Append to the previous heading's text
            merged[-1]["text"] = merged[-1]["text"].rstrip() + " " + cand["text"]
            merged[-1]["score"] = max(merged[-1]["score"], cand["score"])
        else:
            merged.append(cand)

    # ── Pass 3: assign levels using numbering pattern (overrides font ratio)
    for h in merged:
        num_level = _level_from_numbering(h["text"])
        if num_level is not None:
            h["level"] = num_level

    headings = merged
    return headings


def _headings_from_docx_metadata(paragraphs: list[dict]) -> list[HeadingDict]:
    """
    Detect headings from DOCX paragraph metadata.

    Pass 1 — explicit style names ("Heading 1", "Title", etc.)
             These are definitive; no scoring needed.
    Pass 2 — heuristic fallback if Pass 1 found zero headings
             (handles poorly-styled documents).
    """
    headings: list[HeadingDict] = []

    for para in paragraphs:
        text       = para.get("text", "").strip()
        style_name = para.get("style_name", "Normal").lower()
        font_size  = para.get("font_size", 12.0)
        is_bold    = para.get("is_bold", False)
        para_index = para.get("para_index", 0)

        if not text:
            continue

        # ── Pass 1: explicit heading/title styles ────────────────────
        if style_name in DOCX_STYLE_LEVELS:
            headings.append(HeadingDict(
                level      = DOCX_STYLE_LEVELS[style_name],
                text       = text,
                font_size  = font_size,
                is_bold    = is_bold,
                para_index = para_index,
            ))
            continue

        if "heading" in style_name:
            level_match = re.search(r"\d+", style_name)
            level = int(level_match.group()) if level_match else 1
            headings.append(HeadingDict(
                level      = level,
                text       = text,
                font_size  = font_size,
                is_bold    = is_bold,
                para_index = para_index,
            ))

    # ── Pass 2: fallback heuristics if no styled headings found ──────
    if not headings:
        body_size = (
            median(p["font_size"] for p in paragraphs if p.get("font_size", 0) > 0)
            if paragraphs else 12.0
        )
        for para in paragraphs:
            text       = para.get("text", "").strip()
            font_size  = para.get("font_size", 12.0)
            is_bold    = para.get("is_bold", False)
            para_index = para.get("para_index", 0)
            if not text:
                continue
            score = _score_span(text, font_size, is_bold, body_size)
            if score >= HEADING_SCORE_THRESHOLD:
                headings.append(HeadingDict(
                    level      = _size_level(font_size, body_size),
                    text       = text,
                    font_size  = font_size,
                    is_bold    = is_bold,
                    para_index = para_index,
                    score      = score,
                ))

    return headings


# ─────────────────────────────────────────────
#  Unified entry point
# ─────────────────────────────────────────────

def extract_headings(source) -> list[HeadingDict]:
    """
    Extract headings from a file path, UploadedFile, or pre-computed
    FileResult dict from file_handler.handle_file().

    Accepts:
        • str / UploadedFile  – passed to handle_file() for extraction
        • FileResult dict     – used as-is (avoids re-parsing the file)

    Returns:
        List of HeadingDict in document order.
    """
    from file_handler import handle_file

    if isinstance(source, dict) and "metadata" in source:
        result = source          # already a FileResult
    else:
        result = handle_file(source)

    return extract_headings_from_metadata(result["metadata"], result["file_type"])


# ─────────────────────────────────────────────
#  Table of Contents builder
# ─────────────────────────────────────────────

def build_table_of_contents(headings: list[HeadingDict]) -> str:
    """
    Render headings as a plain-text Table of Contents with indentation.

    Example output:
        Table of Contents
        ══════════════════════════════════════════════════
          ARTIFICIAL INTELLIGENCE OVERVIEW
        1.  Introduction  ·····················  p.1
            1.1  Background  ··················  p.1
            1.2  Motivation  ··················  p.2
        2.  Methodology  ······················  p.3

    Args:
        headings: Output of extract_headings() or extract_headings_from_metadata().

    Returns:
        Formatted multi-line string ready for display or Streamlit st.text().
    """
    if not headings:
        return "(No headings detected)"

    lines    = ["Table of Contents", "═" * 50]
    counters = [0] * 10   # per-level section counters

    for h in headings:
        level = h.get("level", 99)
        text  = h.get("text", "")
        page  = h.get("page", None)
        para  = h.get("para_index", None)

        # Title / Subtitle — no numbering, centred feel
        if level == 0:
            lines.append(f"\n  {text.upper()}")
            continue

        depth = min(level, len(counters) - 1)
        counters[depth] += 1
        for d in range(depth + 1, len(counters)):
            counters[d] = 0   # reset deeper counters

        # Section number e.g. "1.", "2.3.", "1.2.4."
        number = ".".join(str(counters[d]) for d in range(1, depth + 1)) + "."
        indent = "    " * (depth - 1)

        # Location indicator
        location = f"p.{page}" if page else (f"¶{para}" if para is not None else "")

        # Dot leader — fills gap between title and page number
        prefix   = f"{indent}{number}  {text}"
        dots_len = max(2, 48 - len(prefix) - len(location))
        dots     = "·" * dots_len

        lines.append(f"{prefix}  {dots}  {location}".rstrip())

    return "\n".join(lines)


# ─────────────────────────────────────────────
#  Shared heuristic helper (kept for legacy use)
# ─────────────────────────────────────────────

def _looks_like_heading(text: str) -> bool:
    """Fallback heuristic for plain text with no metadata."""
    words = text.split()
    if not words or not text:
        return False
    is_short     = len(words) <= 10
    no_end_punct = text[-1] not in ".,:;!?"
    is_cased     = text.isupper() or _is_title_case(text)
    no_common    = not any(
        w.lower() in {"the", "a", "an", "and", "but", "or", "in", "of"}
        for w in words[:2]
    )
    return is_short and no_end_punct and is_cased and no_common


# ─────────────────────────────────────────────
#  Pretty printer (debug view)
# ─────────────────────────────────────────────

def display_headings(headings: list[HeadingDict]) -> None:
    """Print headings with indentation by level for quick debugging."""
    if not headings:
        print("  (No headings detected)")
        return

    for h in headings:
        level  = h.get("level", 99)
        text   = h.get("text", "")
        indent = "  " * min(level, 5)
        page   = f"  [p.{h['page']}]"       if "page"       in h else ""
        para   = f"  [¶{h['para_index']}]"  if "para_index" in h else ""
        size   = f"  {h['font_size']}pt"    if "font_size"  in h else ""
        bold   = "  BOLD"                   if h.get("is_bold") else ""
        score  = f"  score={h['score']}"    if "score"      in h else ""
        label  = f"H{level}" if level < 10 else "H?"
        print(f"{indent}{label}: {text}{page}{para}{size}{bold}{score}")


# ─────────────────────────────────────────────
#  Smoke test
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from file_handler import handle_file

    if len(sys.argv) < 2:
        print("Usage: python heading_extractor.py <file.pdf|file.docx>")
        sys.exit(1)

    result   = handle_file(sys.argv[1])
    headings = extract_headings_from_metadata(result["metadata"], result["file_type"])

    print(f"\n📄 File     : {result['filename']}")
    print(f"📂 Type     : {result['file_type'].upper()}")
    print(f"📑 Headings : {len(headings)} found\n")

    print("── Debug view ───────────────────────────────────────────────")
    display_headings(headings)

    print("\n\n── Table of Contents ────────────────────────────────────────")
    print(build_table_of_contents(headings))
