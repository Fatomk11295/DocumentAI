# Document AI — 100 % Local NLP Pipeline

> Extractive summarisation · Heading detection · Semantic search  
> No API keys. No cloud. Runs entirely on your machine.

---

## What It Does

Upload any PDF or DOCX document and get:

| Feature | How |
|---|---|
| **Extractive Summary** | LexRank (graph-based TextRank) per section, max 2 sentences/section |
| **Table of Contents** | Font-size + bold + numbering heuristics detect headings automatically |
| **Semantic Search** | `nomic-embed-text-v1.5` sentence embeddings + cosine similarity |
| **Arabic support** | Auto-detected; RTL text fixed, frequency-based summarisation used |

---

## Pipeline Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     User uploads file                   │
└──────────────────────────┬──────────────────────────────┘
                           │
                    file_handler.py
                   (PDF or DOCX input)
                           │
          ┌────────────────┴─────────────────┐
          │                                  │
  extract_pdf_text.py              extract_docx_text.py
  PyMuPDF → per-span               python-docx → per-paragraph
  font metadata                    style metadata
  + RTL bidi fix (Arabic)
          │                                  │
          └────────────────┬─────────────────┘
                           │
                    (plain_text, metadata)
                           │
          ┌────────────────┼──────────────────┐
          │                │                  │
          ▼                ▼                  ▼
  sentence_tokenizer  heading_extractor  language_utils
  clean → segment     5-signal scoring   detect Arabic/English
  POS verb filter     number patterns    fix_arabic_text()
  lemmatize           merge wrapped
                      lines → TOC
          │                │
          ▼                │
      summarizer  ◄────────┘
  LexRank per section     (headings used to split document)
  or Arabic freq-based
  bullet preservation
  MAX 2 sentences/section
  MAX 15 sentences total
          │
          ▼
     semantic_search
  nomic-embed-text-v1.5
  cosine similarity
          │
          ▼
        app.py
    Streamlit UI
```

---

## File Reference

| File | Role |
|---|---|
| `app.py` | Streamlit web UI — ties all steps together |
| `file_handler.py` | Unified entry point; dispatches to PDF/DOCX extractor |
| `extract_pdf_text.py` | PyMuPDF text + per-span font metadata extraction |
| `extract_docx_text.py` | python-docx text + per-paragraph style metadata |
| `language_utils.py` | Language detection (langdetect) + Arabic bidi/reshape fix |
| `sentence_tokenizer.py` | Clean → sentence-split → POS verb filter → lemmatize |
| `summarizer.py` | LexRank (English) / frequency-based (Arabic); section-aware |
| `heading_extractor.py` | 5-signal heuristic scorer; numbering-pattern level assignment |
| `semantic_search.py` | `SemanticSearchEngine` class using sentence-transformers |
| `verify_checklist.py` | Automated proof: no external APIs, local model, score tests |
| `test_heading_accuracy.py` | Visual inspection / CSV export / ground-truth eval for headings |

---

## Setup

### 1 · Prerequisites

```bash
# Python 3.10+ required
# Install Tesseract OCR (needed for image-based PDFs)
brew install tesseract        # macOS
# sudo apt install tesseract-ocr  # Ubuntu/Debian
```

### 2 · Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3 · Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4 · Download NLTK data (one-time)

```bash
python3 -c "
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger_eng')
"
```

### 5 · Install Streamlit

```bash
pip install streamlit
```

---

## Running the App

```bash
.venv/bin/streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

1. **Upload** a PDF or DOCX from the left sidebar
2. The language (🇬🇧 English / 🇸🇦 Arabic) is detected automatically
3. Adjust the **Summary length** slider (default 15 %)
4. Use the three tabs:

| Tab | What you get |
|---|---|
| 📝 Summary | Section-by-section or global extractive summary |
| 📑 Table of Contents | Detected headings with level, page, score |
| 🔍 Semantic Search | Query the document with natural language |

---

## Running Individual Modules

```bash
# Test heading detection on a PDF
.venv/bin/python test_heading_accuracy.py doc-1.pdf

# Export headings to CSV for manual review
.venv/bin/python test_heading_accuracy.py doc-1.pdf --csv headings.csv

# Run the automated checklist (proves no external APIs used)
.venv/bin/python verify_checklist.py

# Test PDF extraction directly
.venv/bin/python extract_pdf_text.py doc-1.pdf

# Test DOCX extraction directly
.venv/bin/python extract_docx_text.py doc-2.docx
```

---

## Heading Detection — How It Works

Each PDF text span is scored against 5 signals (max score = 7):

| Signal | Weight | Fires when… |
|---|---|---|
| `large_font` | 2 | font size > body median × 1.05 |
| `bold` | 2 | bold flag set OR font name contains Bold/Heavy/Black |
| `short` | 1 | ≤ 12 words |
| `no_punct` | 1 | does not end with `. , : ; ! ?` |
| `cased` | 1 | Title Case or ALL CAPS (skipped for Arabic) |

**Threshold:** score ≥ 4 → classified as heading.

**Level assignment** (priority order):
1. Numbering pattern: `1.` → H1, `1.1.` → H2, `1.1.1.` → H3, `1.1.1.1.` → H4
2. Font-size ratio vs body median: ≥ 2× → H1, ≥ 1.4× → H2, ≥ 1.15× → H3, ≥ 1.05× → H4

Consecutive bold spans on the same page with the same font size are **merged** (handles headings that wrap across lines in a PDF).

---

## Summarisation — How It Works

### English
Uses **sumy LexRank** — a graph-based algorithm (similar to PageRank) where:
- Nodes = sentences
- Edges = cosine similarity of TF-IDF vectors
- The most *central* sentences (connected to many others) are selected

**Section-aware mode** (recommended): headings split the document into sections; each section is summarised independently, then combined. This prevents important sentences from one section crowding out sentences from another.

**Per-section cap:** each section contributes at most **2 sentences** to the final summary — mirroring how a human reader mentally reduces a sub-section to 1–2 key points before moving on.

**Stopwords:** standard English stopword list minus negations (`not`, `no`, `never`, `without`, `unless`, `shall`, `must`…) — removing negations would make "does not apply" and "does apply" score identically.

### Arabic
Uses **frequency-based extraction**: words are counted across the document; sentences are scored by the sum of their word frequencies; top-N sentences are returned in original order.

**Limits:** max 15 sentences (global); max 2 sentences per section.

---

### Design Goal: Abstractive Summarisation

A true human summary does not just select sentences — it **paraphrases and synthesises** them into a new statement of the document's aims. This is the capability that extractive methods fundamentally cannot provide.

We intentionally chose **not to integrate an LLM** (e.g. Mistral-7B via llama.cpp) for this step, in order to keep the pipeline:

- **Fully local** — no model downloads beyond the sentence-transformer
- **Deterministic** — the same document always produces the same summary
- **Transparent** — every output sentence is traceable back to the source verbatim
- **Fast** — no GPU required; runs on any machine in seconds

The trade-off is accepted: the summaries are extractive, not abstractive.

---

## Semantic Search — How It Works

Uses **`nomic-embed-text-v1.5`** (137 M parameters, 768-dim embeddings, 8192-token context, runs on CPU):

1. All sentences are prefixed with `"search_document: "` and encoded once when the document loads (cached in session)
2. The query is prefixed with `"search_query: "` and encoded at search time
3. Cosine similarity is computed between the query vector and all sentence vectors
4. Results are ranked and returned with scores

> The task prefixes (`search_document:` / `search_query:`) are required by the model — it was trained with them to distinguish retrieval context from document context, which improves accuracy compared to encoding both without prefixes.

| Score range | Meaning |
|---|---|
| 0.7 – 1.0 | Near-identical meaning |
| 0.5 – 0.7 | Strongly related |
| 0.3 – 0.5 | Moderately related |
| 0.0 – 0.3 | Weak / unrelated |

The model is downloaded once (~270 MB) and cached at `~/.cache/huggingface/hub/`.

---

## Arabic Document Support

| Step | What happens |
|---|---|
| Extraction | PyMuPDF extracts text; `python-bidi` + `arabic-reshaper` fix reversed RTL word order |
| Detection | `langdetect` + Arabic Unicode ratio (≥ 20 % Arabic chars → Arabic) |
| Tokenization | Arabic-aware sentence splitting on `.  !  ?  ؟` boundaries |
| Summarisation | Frequency-based (sumy LexRank has no Arabic stemmer) |
| Heading scoring | `cased` signal disabled (Arabic has no case concept) |
| UI display | Summary rendered with `dir="rtl"` for correct right-to-left display |

---

## Design Principles

- **No external APIs** — everything runs locally after first model download
- **No hallucinations** — extractive only; every output sentence comes from the source document verbatim
- **Explainable** — heading scores show which signals fired; search shows cosine scores
- **Pipeline order** — Extract → Clean → Segment → POS filter → Tokenize → Score (never tokenize before cleaning)
- **Domain-aware stopwords** — negations and modal verbs are preserved
