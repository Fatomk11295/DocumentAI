import io
from docx import Document
from PIL import Image
import pytesseract


def extract_text_from_images(docx_path: str) -> list[str]:
    """
    Extract embedded images from a .docx file and run OCR on each one.

    Args:
        docx_path: Path to the Word document.

    Returns:
        A list of OCR-extracted text strings, one per image.
    """
    image_texts = []

    # A .docx file is a ZIP archive; open it to access embedded images
    import zipfile
    with zipfile.ZipFile(docx_path, "r") as docx_zip:
        image_files = [f for f in docx_zip.namelist() if f.startswith("word/media/")]

        if not image_files:
            print("  (No embedded images found)")
            return image_texts

        for image_file in image_files:
            with docx_zip.open(image_file) as img_data:
                try:
                    image = Image.open(io.BytesIO(img_data.read()))
                    ocr_text = pytesseract.image_to_string(image).strip()
                    print(f"  🖼️  {image_file.split('/')[-1]}: ", end="")
                    if ocr_text:
                        print(f"\n{ocr_text}")
                        image_texts.append(ocr_text)
                    else:
                        print("[No text detected]")
                except Exception as e:
                    print(f"  ⚠️  Could not process {image_file}: {e}")

    return image_texts


def extract_docx_with_metadata(docx_source) -> tuple[str, list[dict]]:
    """
    Extract text AND paragraph-level style metadata from a DOCX file.

    Each paragraph becomes one entry in the metadata list:
        {
            "text":       str,   # paragraph text
            "font_size":  float, # max pt size found in the paragraph's runs
                                 # (falls back to 12.0 if unset)
            "is_bold":    bool,  # True if ANY run in the paragraph is bold
            "style_name": str,   # e.g. "Heading 1", "Normal", "Title"
            "para_index": int,   # 0-based paragraph index
        }

    Args:
        docx_source: Either a file-path string OR raw ``bytes`` (from a
                     Streamlit UploadedFile).

    Returns:
        (plain_text, metadata_blocks)
        plain_text      – all paragraph texts joined with newlines
        metadata_blocks – list of paragraph dicts described above
    """
    import io as _io
    if isinstance(docx_source, bytes):
        document = Document(_io.BytesIO(docx_source))
    else:
        document = Document(docx_source)

    metadata_blocks: list[dict] = []
    plain_parts: list[str] = []

    for idx, para in enumerate(document.paragraphs):
        text = para.text.strip()
        if not text:
            continue

        style_name = para.style.name if para.style else "Normal"

        # ── gather run-level font info ───────────────────────────────
        run_sizes: list[float] = []
        any_bold = False

        for run in para.runs:
            # run.bold can be True / False / None (inherits from style)
            if run.bold:
                any_bold = True

            if run.font.size:                        # size is in EMUs (pt × 12700)
                run_sizes.append(run.font.size / 12700.0)

        # Fall back to 12 pt if no explicit size is set on any run
        font_size = round(max(run_sizes), 2) if run_sizes else 12.0

        # Style-name bold fallback: "Heading" styles are implicitly bold
        if not any_bold and "heading" in style_name.lower():
            any_bold = True

        plain_parts.append(text)
        metadata_blocks.append({
            "text":       text,
            "font_size":  font_size,
            "is_bold":    any_bold,
            "style_name": style_name,
            "para_index": idx,
        })

    plain_text = "\n".join(plain_parts)
    return plain_text, metadata_blocks


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python extract_docx_text.py <path_to_docx>")
        sys.exit(1)

    docx_path = sys.argv[1]
    try:
        text, blocks = extract_docx_with_metadata(docx_path)
        print(f"✅ Extracted {len(blocks)} paragraphs from {docx_path}")
    except FileNotFoundError:
        print(f"❌ File not found: {docx_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ An error occurred: {e}")
        sys.exit(1)
