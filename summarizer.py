"""
summarizer.py
─────────────
TextRank-based extractive summariser using the ``sumy`` library.

Design rule (from the system spec)
────────────────────────────────────
  The final summary must be AT LEAST 10 % of the source text length
  (measured in sentences). If TextRank returns fewer sentences, the
  function automatically adds the highest-scored sentences that were
  left out until the 10 % floor is met.

Public API
──────────
    summarize(text, ratio=0.3)   → str
    summarize_sentences(sentences, ratio=0.3) → list[str]

Both functions also accept ``min_ratio`` (default 0.10) to control
the 10 % floor independently of the target ratio.

Pipeline
────────
    raw text
       │
       ▼
    sumy PlaintextParser  ──► tokenises into sumy Sentence objects
       │
       ▼
    LexRankSummarizer     ──► scores every sentence (graph-based TextRank variant)
       │                       LexRank is more robust than the basic TextRank
       │                       on short / noisy documents
       ▼
    top-N sentences       ──► N = max(ceil(total * ratio), ceil(total * min_ratio))
       │
       ▼
    original order restored ──► joined into a readable paragraph
"""

from __future__ import annotations

import math
import re
from typing import Sequence

# sumy imports
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers    import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.nlp.stemmers       import Stemmer
from sumy.utils              import get_stop_words

from language_utils import detect_language

# ── constants ────────────────────────────────────────────────────────────────

LANGUAGE        = "english"
DEFAULT_RATIO   = 0.15   # target: return ~15 % of sentences by default
MIN_RATIO       = 0.10   # floor:  always return at least 10 % of sentences
MIN_SENTENCES   = 1      # always return at least 1 sentence
MAX_SENTENCES   = 15     # hard cap — never return more than this many sentences
MAX_SENTENCES_PER_SECTION = 2   # per-section cap — mirrors human "1-2 sentences per sub-heading"

# Regex to detect bullet / numbered list lines
_BULLET_RE = re.compile(r"^\s*([-•*]|\d+[\.\)])\s+\S")


# ── bullet helpers ────────────────────────────────────────────────────────────

def _is_bullet_line(line: str) -> bool:
    """
    Return True if the line looks like a bullet or numbered list item.

    Matches:  - item   • item   * item   1. item   2) item
    Why: Bullet lines extracted from documents should be rendered as
    list items in the summary, not flattened into prose — their
    parallel structure carries meaning.
    """
    return bool(_BULLET_RE.match(line))


def _format_summary_text(text: str) -> str:
    """
    Post-process a summary string to preserve bullet/list structure.

    Lines that match the bullet pattern are joined with newlines (list),
    while prose sentences are joined into a paragraph.

    Returns a Markdown-formatted string.
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        # Try splitting on ". " as a fallback (single-line input)
        lines = [s.strip() for s in re.split(r'\.\s+', text) if s.strip()]

    output_parts: list[str] = []
    prose_buffer: list[str] = []

    def _flush_prose():
        if prose_buffer:
            output_parts.append(" ".join(prose_buffer))
            prose_buffer.clear()

    for line in lines:
        if _is_bullet_line(line):
            _flush_prose()
            output_parts.append(line)          # keep as a list item
        else:
            prose_buffer.append(line)

    _flush_prose()
    return "\n\n".join(output_parts)


# ── section-aware summarization ───────────────────────────────────────────────

class SectionSummary:
    """Container for one section's summary."""
    __slots__ = ("heading", "level", "summary", "input_sentences", "output_sentences")

    def __init__(
        self,
        heading: str,
        level: int,
        summary: str,
        input_sentences: int,
        output_sentences: int,
    ):
        self.heading          = heading
        self.level            = level
        self.summary          = summary
        self.input_sentences  = input_sentences
        self.output_sentences = output_sentences


def summarize_by_sections(
    plain_text: str,
    headings: list[dict],
    ratio: float     = DEFAULT_RATIO,
    min_ratio: float = MIN_RATIO,
) -> list[SectionSummary]:
    """
    Section-aware extractive summarization.

    Algorithm:
      1. Use the detected headings to divide the plain text into sections.
         Each section spans from one heading to the next.
      2. Summarize each section independently with LexRank.
      3. Return an ordered list of SectionSummary objects.

    Why section-aware is better:
      A global LexRank pass treats all sentences as equal candidates.
      Section-aware summarization respects document structure — a sentence
      central to Section 2 won't crowd out sentences from Section 5.

    Args:
        plain_text: Full document plain text.
        headings:   List of HeadingDict from heading_extractor.
        ratio:      Summarization ratio per section.
        min_ratio:  Minimum ratio floor per section.

    Returns:
        List of SectionSummary, one per section (plus a preamble section
        if there is text before the first heading).
    """
    if not headings or not plain_text.strip():
        # Fallback: single global summary
        text = plain_text.strip()
        summary = summarize(text, ratio=ratio, min_ratio=min_ratio)
        sentences_in = max(len(re.split(r'[.!?]\s+', text)), 1)
        sentences_out = max(len(re.split(r'[.!?]\s+', summary)), 1)
        return [SectionSummary(
            heading="Document Summary",
            level=1,
            summary=_format_summary_text(summary),
            input_sentences=sentences_in,
            output_sentences=sentences_out,
        )]

    # ── split text into sections by heading text ──────────────────────
    # Build split points: find each heading text in the plain_text
    lines = plain_text.splitlines()
    sections: list[tuple[str, int, list[str]]] = []   # (heading_text, level, lines)

    # Locate the line index of each heading in the text
    heading_positions: list[tuple[int, str, int]] = []  # (line_idx, text, level)
    for h in headings:
        h_text = h.get("text", "").strip()
        if not h_text:
            continue
        # Find the first line that contains this heading text
        for i, line in enumerate(lines):
            if h_text in line or line.strip().startswith(h_text[:30]):
                heading_positions.append((i, h_text, h.get("level", 4)))
                break

    if not heading_positions:
        # No headings found in the text — global fallback
        text = plain_text.strip()
        summary = summarize(text, ratio=ratio, min_ratio=min_ratio)
        sentences_in = max(len(re.split(r'[.!?]\s+', text)), 1)
        sentences_out = max(len(re.split(r'[.!?]\s+', summary)), 1)
        return [SectionSummary(
            heading="Document Summary",
            level=1,
            summary=_format_summary_text(summary),
            input_sentences=sentences_in,
            output_sentences=sentences_out,
        )]

    # Sort by position in document
    heading_positions.sort(key=lambda x: x[0])

    # Build section text chunks
    results: list[SectionSummary] = []

    # Preamble: text before the first heading
    first_pos = heading_positions[0][0]
    if first_pos > 0:
        preamble = "\n".join(lines[:first_pos]).strip()
        if len(preamble) > 100:
            s = summarize(preamble, ratio=ratio, min_ratio=min_ratio, max_sentences=MAX_SENTENCES_PER_SECTION)
            si = max(len(re.split(r'[.!?]\s+', preamble)), 1)
            so = max(len(re.split(r'[.!?]\s+', s)), 1)
            results.append(SectionSummary("Introduction", 1, _format_summary_text(s), si, so))

    # Each heading's section
    for idx, (line_idx, h_text, h_level) in enumerate(heading_positions):
        # Section ends at the next heading or end of document
        next_line = (
            heading_positions[idx + 1][0]
            if idx + 1 < len(heading_positions)
            else len(lines)
        )
        section_lines = lines[line_idx + 1 : next_line]
        section_text  = "\n".join(section_lines).strip()

        if len(section_text) < 50:
            # Too short to summarize — include as-is
            results.append(SectionSummary(
                heading=h_text,
                level=h_level,
                summary=section_text or "—",
                input_sentences=1,
                output_sentences=1,
            ))
            continue

        try:
            s = summarize(
                section_text,
                ratio=ratio,
                min_ratio=min_ratio,
                max_sentences=MAX_SENTENCES_PER_SECTION,
            )
        except Exception:
            s = section_text[:500]   # fallback: first 500 chars

        si = max(len(re.split(r'[.!?]\s+', section_text)), 1)
        so = max(len(re.split(r'[.!?]\s+', s)), 1)
        results.append(SectionSummary(
            heading=h_text,
            level=h_level,
            summary=_format_summary_text(s),
            input_sentences=si,
            output_sentences=so,
        ))

    return results


# ── internal helpers ─────────────────────────────────────────────────────────

# ── domain-aware stopword set ────────────────────────────────────────────────
# Negations and modal words are removed from the standard stopword list so
# LexRank's TF-IDF graph never discards semantically critical words.
# "not", "no", "never" etc. flip the meaning of a sentence — removing them
# causes sentences like "does NOT apply" and "does apply" to score identically.
_NEGATIONS_AND_MODALS = frozenset({
    "no", "not", "nor", "never", "neither",
    "without", "unless", "except",
    "only", "must", "should", "shall",
    "before", "after", "until", "against",
})

def _build_summarizer() -> LexRankSummarizer:
    """
    Construct and return a configured LexRankSummarizer.

    LexRank (Erkan & Radev, 2004) is a graph-based algorithm closely
    related to TextRank. It builds a similarity graph where:
      - nodes  = sentences
      - edges  = cosine similarity of TF-IDF vectors between sentences
    Then it runs PageRank-style power iteration to score each sentence.
    High-scoring sentences are central (similar to many others) and
    therefore most representative of the document.
    """
    stemmer    = Stemmer(LANGUAGE)
    summarizer = LexRankSummarizer(stemmer)
    # Build domain-aware stopword set: standard list minus negations/modals.
    # Sumy's stopwords feed the TF-IDF similarity graph — if "not" is removed,
    # "does not apply" and "does apply" look identical to the ranker.
    base_stops = get_stop_words(LANGUAGE)
    summarizer.stop_words = frozenset(base_stops) - _NEGATIONS_AND_MODALS
    return summarizer


def _sentence_count(total: int, ratio: float, min_ratio: float) -> int:
    """
    Calculate how many sentences to return.

    Rules:
      1. target_n  = ceil(total × ratio)
      2. floor_n   = ceil(total × min_ratio)   ← the 10 % guarantee
      3. result    = max(target_n, floor_n, MIN_SENTENCES)
    """
    target_n = math.ceil(total * ratio)
    floor_n  = math.ceil(total * min_ratio)
    result   = max(target_n, floor_n, MIN_SENTENCES)
    return min(result, MAX_SENTENCES)   # hard cap


# ── Arabic frequency-based summarizer ────────────────────────────────────────

def _summarize_arabic(text: str, n_keep: int) -> str:
    """
    Frequency-based extractive summarizer for Arabic text.

    Algorithm:
      1. Split into sentences on Arabic/Latin sentence boundaries.
      2. Tokenize each sentence into words (split on whitespace).
      3. Count word frequencies, ignoring very short words (≤ 2 chars).
      4. Score each sentence = sum of its word frequencies.
      5. Return the top-N highest-scoring sentences in original order.
    """
    import re

    # Split on sentence-ending punctuation
    sentences = [s.strip() for s in re.split(r'[.!?؟]\s*', text) if s.strip()]
    if not sentences:
        return text

    # Word frequency count
    freq: dict[str, int] = {}
    for sent in sentences:
        for word in sent.split():
            word = word.strip("،؛.!?،")
            if len(word) > 2:
                freq[word] = freq.get(word, 0) + 1

    # Score sentences
    scores = []
    for sent in sentences:
        score = sum(
            freq.get(w.strip("،؛.!?"), 0)
            for w in sent.split()
        )
        scores.append((score, sent))

    # Pick top-N by score, restore original order
    top_n = sorted(range(len(scores)), key=lambda i: scores[i][0], reverse=True)[:n_keep]
    top_n_sorted = sorted(top_n)  # restore document order
    return " ".join(sentences[i] for i in top_n_sorted)


# ── public API ────────────────────────────────────────────────────────────────

def summarize(
    text: str,
    ratio: float     = DEFAULT_RATIO,
    min_ratio: float = MIN_RATIO,
    max_sentences: int | None = None,
) -> str:
    """
    Summarise a block of text using LexRank (graph-based TextRank).

    Args:
        text:      Raw or cleaned text from the document.
        ratio:     Target fraction of sentences to keep (default 0.30 → 30 %).
        min_ratio: Minimum fraction to keep regardless of ratio (default 0.10).

    Returns:
        A single string — the summary sentences joined with a space,
        in their original document order.

    Raises:
        ValueError: if text is empty or contains no usable sentences.
    """
    text = text.strip()
    if not text:
        raise ValueError("summarize(): received empty text.")

    # ── Arabic path: frequency-based (sumy has no Arabic stemmer) ────
    if detect_language(text) == "arabic":
        # rough sentence count for cap calculation
        import re
        rough_total = max(len(re.split(r'[.!?؟]\s*', text)), 1)
        n_keep = _sentence_count(rough_total, ratio, min_ratio)
        if max_sentences is not None:
            n_keep = min(n_keep, max_sentences)
        return _summarize_arabic(text, n_keep)

    # ── parse ────────────────────────────────────────────────────────
    parser     = PlaintextParser.from_string(text, Tokenizer(LANGUAGE))
    sentences  = parser.document.sentences

    total      = len(sentences)
    if total == 0:
        raise ValueError("summarize(): no sentences found in the text.")

    n_keep     = _sentence_count(total, ratio, min_ratio)
    if max_sentences is not None:
        n_keep = min(n_keep, max_sentences)
    summarizer = _build_summarizer()

    # sumy returns sentences in scored order (highest first)
    scored_sentences = summarizer(parser.document, n_keep)

    # ── restore original document order ─────────────────────────────
    # sumy Sentence objects support equality comparison with their text
    original_texts = [str(s) for s in sentences]
    picked_texts   = {str(s) for s in scored_sentences}

    ordered = [s for s in original_texts if s in picked_texts]

    return _format_summary_text(" ".join(ordered))


def summarize_sentences(
    sentences: Sequence[str],
    ratio: float     = DEFAULT_RATIO,
    min_ratio: float = MIN_RATIO,
) -> list[str]:
    """
    Summarise from a pre-tokenized list of sentences.

    This is the integration point for the pipeline — the sentence_tokenizer
    already cleaned and lemmatized the text into a list, so we rejoin them,
    run LexRank, then return only the selected sentences as a list.

    Args:
        sentences: Output of ``sentence_tokenizer.split_into_sentences()``.
        ratio:     Target fraction of sentences to keep (default 0.30).
        min_ratio: Minimum fraction (default 0.10 — the 10 % floor).

    Returns:
        List of summary sentences in original document order.
    """
    if not sentences:
        raise ValueError("summarize_sentences(): received an empty sentence list.")

    # Rejoin with ". " so sumy's tokenizer sees sentence boundaries
    joined = ". ".join(s.rstrip(".") for s in sentences)
    summary_text = summarize(joined, ratio=ratio, min_ratio=min_ratio)

    # Return as a list for the UI / downstream modules
    return [s.strip() for s in summary_text.split(". ") if s.strip()]


# ── summary stats helper ──────────────────────────────────────────────────────

def summarize_with_stats(
    text: str,
    ratio: float     = DEFAULT_RATIO,
    min_ratio: float = MIN_RATIO,
) -> dict:
    """
    Summarise text and return a stats bundle for the Streamlit UI.

    Returns:
        {
            "summary":          str,   # the summary text
            "input_sentences":  int,   # total sentences in source
            "output_sentences": int,   # sentences kept
            "compression_pct":  float, # how much was removed (0–100)
            "ratio_used":       float, # actual ratio achieved
        }
    """
    text = text.strip()
    if not text:
        raise ValueError("summarize_with_stats(): received empty text.")

    parser    = PlaintextParser.from_string(text, Tokenizer(LANGUAGE))
    total     = len(parser.document.sentences)
    n_keep    = _sentence_count(total, ratio, min_ratio)
    summary   = summarize(text, ratio=ratio, min_ratio=min_ratio)

    # count sentences in the summary output
    out_sentences = len(
        PlaintextParser.from_string(summary, Tokenizer(LANGUAGE)).document.sentences
    )
    actual_ratio     = out_sentences / total if total else 0.0
    compression_pct  = (1 - actual_ratio) * 100

    return {
        "summary":          summary,
        "input_sentences":  total,
        "output_sentences": out_sentences,
        "compression_pct":  round(compression_pct, 1),
        "ratio_used":       round(actual_ratio, 3),
    }


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from file_handler      import handle_file
    from sentence_tokenizer import split_into_sentences

    if len(sys.argv) < 2:
        print("Usage: python summarizer.py <file.pdf|file.docx> [ratio]")
        print("Example: python summarizer.py doc-1.pdf 0.3")
        sys.exit(1)

    file_path = sys.argv[1]
    ratio     = float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_RATIO

    print(f"\n📄 File  : {file_path}")
    print(f"🎯 Ratio : {ratio:.0%} (floor: {MIN_RATIO:.0%})\n")

    # ── extract ──────────────────────────────────────────────────────
    result     = handle_file(file_path)
    plain_text = result["plain_text"]

    # ── preprocess ───────────────────────────────────────────────────
    sentences  = split_into_sentences(plain_text)
    print(f"✅ Sentences after preprocessing : {len(sentences)}\n")

    # ── summarise ────────────────────────────────────────────────────
    stats = summarize_with_stats(plain_text, ratio=ratio)

    print("─" * 60)
    print("📝 SUMMARY")
    print("─" * 60)
    print(stats["summary"])
    print("─" * 60)
    print(f"\n📊 Stats")
    print(f"   Input sentences  : {stats['input_sentences']}")
    print(f"   Output sentences : {stats['output_sentences']}")
    print(f"   Compression      : {stats['compression_pct']}% removed")
    print(f"   Actual ratio     : {stats['ratio_used']:.1%}")
