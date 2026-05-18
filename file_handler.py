"""
file_handler.py
───────────────
Unified entry point for the document processing pipeline.

Responsibilities
────────────────
1. Accept either a **file path** (str) or a **Streamlit UploadedFile** object.
2. Detect the file type (.pdf / .docx) from the filename or extension.
3. Dispatch to the correct extractor and return a consistent result bundle.

Return shape
────────────
handle_file() always returns a ``FileResult`` TypedDict:

    {
        "plain_text":    str,        # full document text (for summariser / search)
        "metadata":      list[dict], # per-span (PDF) or per-paragraph (DOCX) dicts
        "file_type":     str,        # "pdf" or "docx"
        "filename":      str,        # original filename
    }

Metadata dict keys (common to both PDF and DOCX)
──────────────────────────────────────────────────
    text        str    – the span / paragraph text
    font_size   float  – point size
    is_bold     bool   – True if bold
    page        int    – 1-based page number  (PDF only, absent in DOCX)
    para_index  int    – paragraph index      (DOCX only, absent in PDF)
    font_name   str    – font name            (PDF only)
    style_name  str    – paragraph style      (DOCX only)
    body_font_size float – document median size (PDF only)

Usage examples
──────────────
    # From a file path
    from file_handler import handle_file
    result = handle_file("report.pdf")

    # From a Streamlit upload
    uploaded = st.file_uploader("Upload", type=["pdf", "docx"])
    if uploaded:
        result = handle_file(uploaded)

    plain_text = result["plain_text"]
    metadata   = result["metadata"]
"""

from __future__ import annotations

import os
from typing import TypedDict

from extract_pdf_text  import extract_pdf_with_metadata
from extract_docx_text import extract_docx_with_metadata


# ── TypedDict for IDE autocompletion ──────────────────────────────────────────

class FileResult(TypedDict):
    plain_text: str
    metadata:   list[dict]
    file_type:  str
    filename:   str


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_filename_and_bytes(source) -> tuple[str, bytes | None]:
    """
    Normalise *source* into (filename, raw_bytes_or_None).

    Accepts:
      - a plain file-path string  → reads bytes from disk
      - a Streamlit UploadedFile  → reads .name and .read()
      - a raw (filename, bytes) tuple  → pass-through for tests
    """
    # ── Streamlit UploadedFile (has .name and .read()) ───────────────
    if hasattr(source, "name") and hasattr(source, "read"):
        filename  = source.name
        raw_bytes = source.read()
        return filename, raw_bytes

    # ── (filename, bytes) tuple ──────────────────────────────────────
    if isinstance(source, tuple) and len(source) == 2:
        filename, raw_bytes = source
        return filename, raw_bytes

    # ── plain file-path string ───────────────────────────────────────
    if isinstance(source, str):
        return os.path.basename(source), None   # extractors open path directly

    raise TypeError(
        f"handle_file() expects a file path, UploadedFile, or (name, bytes) tuple. "
        f"Got: {type(source)}"
    )


def _detect_file_type(filename: str) -> str:
    ext = os.path.splitext(filename)[-1].lower()
    if ext == ".pdf":
        return "pdf"
    if ext in (".docx", ".doc"):
        return "docx"
    raise ValueError(
        f"Unsupported file type '{ext}'. Only .pdf and .docx are supported."
    )


# ── public API ────────────────────────────────────────────────────────────────

def handle_file(source) -> FileResult:
    """
    Extract text and font/style metadata from a PDF or DOCX document.

    Args:
        source: One of –
                  • str  – absolute or relative path to a .pdf / .docx file
                  • Streamlit UploadedFile object
                  • (filename: str, data: bytes) tuple  (useful for tests)

    Returns:
        FileResult TypedDict with keys: plain_text, metadata, file_type, filename.

    Raises:
        ValueError  – unsupported file type
        TypeError   – unrecognised source type
        FileNotFoundError – path does not exist (file-path mode only)
    """
    filename, raw_bytes = _get_filename_and_bytes(source)
    file_type = _detect_file_type(filename)

    # The extractors accept either a path (str) or raw bytes
    extractor_input = raw_bytes if raw_bytes is not None else source  # source is str path

    if file_type == "pdf":
        plain_text, metadata = extract_pdf_with_metadata(extractor_input)
    else:
        plain_text, metadata = extract_docx_with_metadata(extractor_input)

    return FileResult(
        plain_text=plain_text,
        metadata=metadata,
        file_type=file_type,
        filename=filename,
    )


# ── quick smoke-test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python file_handler.py <file.pdf|file.docx>")
        sys.exit(1)

    result = handle_file(sys.argv[1])

    print(f"\n📄 File     : {result['filename']}")
    print(f"📂 Type     : {result['file_type'].upper()}")
    print(f"📝 Characters: {len(result['plain_text'])}")
    print(f"🔢 Metadata blocks: {len(result['metadata'])}\n")

    print("── First 5 metadata blocks ──────────────────────────────────")
    for block in result["metadata"][:5]:
        size   = block.get("font_size", "?")
        bold   = "BOLD" if block.get("is_bold") else "    "
        source = f"p{block['page']}" if "page" in block else f"¶{block['para_index']}"
        print(f"  [{source}] {bold} {size:>5} pt  │  {block['text'][:80]}")
