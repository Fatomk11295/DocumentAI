import io
import fitz  # PyMuPDF
from PIL import Image
import pytesseract
from statistics import median
from language_utils import fix_arabic_text, is_arabic


def extract_images_from_page(page, page_number: int) -> list[str]:
    """
    Extract all images from a PDF page and run OCR on each one.

    Args:
        page: A PyMuPDF page object.
        page_number: The current page number (for display).

    Returns:
        A list of OCR-extracted text strings, one per image.
    """
    image_texts = []
    image_list = page.get_images(full=True)

    if not image_list:
        return image_texts

    print(f"  🖼️  Found {len(image_list)} image(s) on page {page_number + 1}:")

    pdf_document = page.parent  # access parent document for xref lookup
    for img_index, img in enumerate(image_list):
        xref = img[0]  # image reference number
        try:
            base_image = pdf_document.extract_image(xref)
            image_bytes = base_image["image"]
            image = Image.open(io.BytesIO(image_bytes))
            ocr_text = pytesseract.image_to_string(image).strip()

            print(f"    Image {img_index + 1}: ", end="")
            if ocr_text:
                print(f"\n    {ocr_text}")
                image_texts.append(ocr_text)
            else:
                print("[No text detected]")
        except Exception as e:
            print(f"    ⚠️  Could not process image {img_index + 1}: {e}")

    return image_texts


def extract_pdf_with_metadata(pdf_source) -> tuple[str, list[dict]]:
    """
    Extract text AND per-span font metadata from a PDF using PyMuPDF's
    structured ``page.get_text("dict")`` output.

    Each text span in the PDF becomes one entry in the metadata list:
        {
            "text":      str,    # the span's raw text
            "font_size": float,  # point size of the font
            "is_bold":   bool,   # True if font name contains Bold/Heavy
                                 # OR the bold bit (flag & 16) is set
            "font_name": str,    # e.g. "Arial-BoldMT"
            "page":      int,    # 1-based page number
        }

    A ``body_font_size`` key is also injected into every dict so that
    downstream heuristics can compare each span to the document median.

    Args:
        pdf_source: Either a file-path string OR raw ``bytes`` (from a
                    Streamlit UploadedFile).

    Returns:
        (plain_text, metadata_blocks)
        plain_text      – full document text, pages joined with newlines
        metadata_blocks – list of span dicts described above
    """
    # ── open from path or raw bytes ─────────────────────────────────
    if isinstance(pdf_source, bytes):
        pdf_document = fitz.open(stream=pdf_source, filetype="pdf")
    else:
        pdf_document = fitz.open(pdf_source)

    all_spans: list[dict] = []
    plain_pages: list[str] = []

    with pdf_document:
        for page_num in range(pdf_document.page_count):
            page = pdf_document.load_page(page_num)

            # ── plain text (for summarizer / search) ────────────────
            plain_pages.append(page.get_text())

            # ── structured dict for font metadata ───────────────────
            page_dict = page.get_text("dict")           # full layout tree
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:              # 0 = text, 1 = image
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        raw_text = span.get("text", "").strip()
                        if not raw_text:
                            continue

                        font_name = span.get("font", "")
                        font_size = round(span.get("size", 0.0), 2)
                        flags     = span.get("flags", 0)

                        # Bold detection: PyMuPDF flag bit 4 (value 16)
                        # OR font name contains "Bold" / "Heavy" / "Black"
                        is_bold = bool(flags & 16) or any(
                            kw in font_name
                            for kw in ("Bold", "Heavy", "Black", "Demi")
                        )

                        all_spans.append({
                            "text":      raw_text,
                            "font_size": font_size,
                            "is_bold":   is_bold,
                            "font_name": font_name,
                            "page":      page_num + 1,   # 1-based
                        })

    # ── compute document-wide median body font size ─────────────────
    if all_spans:
        body_font_size = median(s["font_size"] for s in all_spans if s["font_size"] > 0)
        for span in all_spans:
            span["body_font_size"] = body_font_size

    plain_text = "\n".join(plain_pages)

    # ── fix Arabic RTL text order if document is Arabic ──────────────
    if is_arabic(plain_text):
        plain_text = fix_arabic_text(plain_text)
        for span in all_spans:
            span["text"] = fix_arabic_text(span["text"])

    return plain_text, all_spans


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extract_pdf_text.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    try:
        text, spans = extract_pdf_with_metadata(pdf_path)
        print(f"✅ Extracted {len(spans)} spans from {pdf_path}")
    except FileNotFoundError:
        print(f"❌ File not found: {pdf_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ An error occurred: {e}")
        sys.exit(1)
