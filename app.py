"""
app.py
──────
Streamlit UI — ties together all four pipeline steps:

    Step 1 │ file_handler       → extract text + font metadata
    Step 2 │ summarizer         → LexRank extractive summary (≥10 % floor)
    Step 3 │ heading_extractor  → font-size heuristics → Table of Contents
    Step 4 │ semantic_search    → all-MiniLM-L6-v2 + cosine similarity

Run:
    .venv/bin/streamlit run app.py
"""

import streamlit as st

from file_handler       import handle_file
from sentence_tokenizer import split_into_sentences
from summarizer         import summarize_with_stats, summarize_by_sections
from heading_extractor  import extract_headings_from_metadata, build_table_of_contents
from semantic_search    import SemanticSearchEngine
from language_utils     import detect_language

# ── page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Document AI",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Document AI — 100 % Local")
st.caption(
    "Summarisation · Heading Detection · Semantic Search  |  "
    "No API keys · Runs entirely on your machine"
)

# ── sidebar — upload ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Upload Document")
    uploaded = st.file_uploader(
        "Choose a PDF or DOCX file",
        type=["pdf", "docx"],
        help="Your file is processed locally — nothing is sent to any server.",
    )

    st.divider()
    st.subheader("⚙️ Settings")
    summary_ratio = st.slider(
        "Summary length (% of sentences to keep)",
        min_value=10, max_value=60, value=30, step=5,
        help="The 10 % floor is always enforced regardless of this setting.",
    ) / 100.0

    top_k = st.slider("Search results to show", min_value=1, max_value=10, value=5)
    min_score = st.slider(
        "Min. similarity score",
        min_value=0.0, max_value=1.0, value=0.0, step=0.05,
        help="Filter out low-confidence results. 0 = show everything.",
    )

    st.divider()
    st.markdown(
        "**Tech Stack**\n"
        "- 📑 PyMuPDF — PDF text + font metadata\n"
        "- 📝 python-docx — DOCX style metadata\n"
        "- 🧠 sumy LexRank — extractive summarisation\n"
        "- 🔍 nomic-embed-text-v1.5 — local semantic search\n"
        "- 📐 scikit-learn — cosine similarity\n"
    )

# ── session state helpers ─────────────────────────────────────────────────────
# We cache the heavy objects in session_state so re-running a query
# doesn't re-parse the file or re-encode all sentences.

def _file_changed() -> bool:
    """True if the user uploaded a different file than last time."""
    if uploaded is None:
        return False
    current_name = uploaded.name
    return st.session_state.get("last_filename") != current_name


if uploaded is None:
    st.info("👈  Upload a PDF or DOCX file in the sidebar to get started.")
    st.stop()

# ── process file (once per upload) ───────────────────────────────────────────
if _file_changed():
    with st.spinner("📖 Extracting text and metadata…"):
        file_bytes = uploaded.read()
        result     = handle_file((uploaded.name, file_bytes))

    with st.spinner("✂️ Tokenising sentences…"):
        sentences = split_into_sentences(result["plain_text"])
        detected_lang = detect_language(result["plain_text"])

    with st.spinner("⚙️ Building semantic index (first run downloads model ~270 MB)…"):
        engine = SemanticSearchEngine()
        engine.index(sentences, show_progress=False)

    # Persist in session state
    st.session_state["last_filename"] = uploaded.name
    st.session_state["result"]        = result
    st.session_state["sentences"]     = sentences
    st.session_state["engine"]        = engine
    st.session_state["language"]      = detected_lang

# Retrieve from session state
result    : dict              = st.session_state["result"]
sentences : list[str]        = st.session_state["sentences"]
engine    : SemanticSearchEngine = st.session_state["engine"]
language  : str              = st.session_state.get("language", "english")

# ── file info banner ──────────────────────────────────────────────────────────
lang_flag = "🇸🇦 Arabic" if language == "arabic" else "🇬🇧 English"
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("File",      result["filename"])
col_b.metric("Type",      result["file_type"].upper())
col_c.metric("Sentences", len(sentences))
col_d.metric("Language",  lang_flag)

st.divider()

# ── tabs ──────────────────────────────────────────────────────────────────────
tab_summary, tab_toc, tab_search = st.tabs([
    "📝 Summary", "📑 Table of Contents", "🔍 Semantic Search"
])

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TAB 1 — SUMMARY                                                        ║
# ╚══════════════════════════════════════════════════════════════════════════╝
with tab_summary:
    st.subheader("Extractive Summary")

    if language == "arabic":
        st.info(
            "🇸🇦 **Arabic document detected.** "
            "Using frequency-based extractive summarisation "
            "(sumy LexRank does not support Arabic)."
        )
        st.caption("Sentences are scored by word frequency — most informative sentences are kept.")
    else:
        st.caption(
            "LexRank selects the most central sentences per section — "
            "no generative AI, no hallucinations."
        )

    # ── Mode toggle ───────────────────────────────────────────────────
    sum_mode = st.radio(
        "Summarization mode",
        ["📑 Section-by-section (recommended)", "📄 Global (single pass)"],
        horizontal=True,
    )

    use_sections = sum_mode.startswith("📑")

    with st.spinner("⚙️ Summarising…"):
        if use_sections and language != "arabic":
            # Section-aware path
            headings_for_sum = extract_headings_from_metadata(
                result["metadata"], result["file_type"]
            )
            section_summaries = summarize_by_sections(
                result["plain_text"],
                headings_for_sum,
                ratio=summary_ratio,
            )
            total_in  = sum(s.input_sentences  for s in section_summaries)
            total_out = sum(s.output_sentences for s in section_summaries)
        else:
            # Global fallback (always used for Arabic)
            stats = summarize_with_stats(result["plain_text"], ratio=summary_ratio)

    # ── Stats row ─────────────────────────────────────────────────────
    if use_sections and language != "arabic":
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sections found",   len(section_summaries))
        m2.metric("Input sentences",  total_in)
        m3.metric("Output sentences", total_out)
        compression = round((1 - total_out / total_in) * 100, 1) if total_in else 0
        m4.metric("Compression",      f"{compression} %")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Input sentences",  stats["input_sentences"])
        m2.metric("Output sentences", stats["output_sentences"])
        m3.metric("Compression",      f"{stats['compression_pct']} %")
        m4.metric("Actual ratio",     f"{stats['ratio_used']:.1%}")

    st.markdown("---")

    # ── Output ────────────────────────────────────────────────────────
    if use_sections and language != "arabic":
        # Render each section with its heading
        for sec in section_summaries:
            # Heading level → Markdown heading size
            heading_md = "#" * min(sec.level + 1, 4)
            st.markdown(f"{heading_md} {sec.heading}")
            st.caption(
                f"_{sec.input_sentences} sentences → {sec.output_sentences} kept_"
            )
            if sec.summary and sec.summary != "—":
                st.markdown(sec.summary)
            st.markdown("")   # small gap
    else:
        # Global / Arabic
        if language == "arabic":
            st.markdown(
                f'<div dir="rtl" style="text-align:right; font-size:1.05em; line-height:1.8">'
                f'{stats["summary"]}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(stats["summary"])

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TAB 2 — TABLE OF CONTENTS                                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝
with tab_toc:
    st.subheader("Detected Headings & Table of Contents")
    st.caption(
        "PDF: scored by font size vs document median + bold flag.  "
        "DOCX: reads explicit 'Heading N' / 'Title' styles."
    )

    headings = extract_headings_from_metadata(result["metadata"], result["file_type"])

    if not headings:
        st.warning("No headings detected in this document.")
    else:
        col_left, col_right = st.columns([1, 2])

        with col_left:
            st.metric("Headings found", len(headings))
            level_counts = {}
            for h in headings:
                lvl = h.get("level", 99)
                level_counts[lvl] = level_counts.get(lvl, 0) + 1
            for lvl, count in sorted(level_counts.items()):
                label = "Title" if lvl == 0 else f"H{lvl}"
                st.write(f"  **{label}** — {count}")

        with col_right:
            toc = build_table_of_contents(headings)
            st.code(toc, language=None)

        # Expandable detail table
        with st.expander("🔎 Raw heading details"):
            rows = []
            for h in headings:
                rows.append({
                    "Level":     h.get("level"),
                    "Text":      h.get("text", "")[:80],
                    "Font size": h.get("font_size"),
                    "Bold":      "✓" if h.get("is_bold") else "",
                    "Page / ¶":  h.get("page") or h.get("para_index"),
                    "Score":     h.get("score", "—"),
                })
            st.dataframe(rows, use_container_width=True)

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  TAB 3 — SEMANTIC SEARCH                                                ║
# ╚══════════════════════════════════════════════════════════════════════════╝
with tab_search:
    st.subheader("Semantic Search")
    st.caption(
        "Powered by **all-MiniLM-L6-v2** running locally on your CPU.  "
        "No internet connection needed after the first download."
    )

    query = st.text_input(
        "Enter your search query",
        placeholder="e.g. What are the main findings?",
    )

    if query.strip():
        with st.spinner("🔍 Searching…"):
            results = engine.search(query, top_k=top_k, min_score=min_score)

        if not results:
            st.info("No results above the minimum similarity threshold.")
        else:
            st.markdown(f"**Top {len(results)} results for:** _{query}_")
            st.markdown("---")

            for rank, r in enumerate(results, 1):
                score     = r["score"]
                sentence  = r["sentence"]
                sent_idx  = r["index"]

                # Colour the score bar: green > 0.5, yellow > 0.3, red otherwise
                if score >= 0.5:
                    colour = "green"
                elif score >= 0.3:
                    colour = "orange"
                else:
                    colour = "red"

                bar_filled = int(score * 20)
                bar = "█" * bar_filled + "░" * (20 - bar_filled)

                with st.container():
                    head_col, score_col = st.columns([4, 1])
                    with head_col:
                        st.markdown(f"**#{rank}** — sentence {sent_idx + 1}")
                    with score_col:
                        st.markdown(
                            f"<span style='color:{colour};font-weight:bold'>"
                            f"score: {score:.4f}</span>",
                            unsafe_allow_html=True,
                        )
                    st.markdown(f"`[{bar}]`")
                    st.write(sentence)
                    st.markdown("---")

        # ── Score transparency section ─────────────────────────────────
        with st.expander("📊 How scores prove the search is working"):
            st.markdown(
                """
**Cosine similarity ranges (0.0 – 1.0):**

| Score range | Interpretation |
|---|---|
| **0.7 – 1.0** | Near-identical meaning |
| **0.5 – 0.7** | Clearly related topic |
| **0.3 – 0.5** | Some semantic overlap |
| **0.0 – 0.3** | Unrelated |

**Why this proves correctness:**
- Results ranked by score — highest = most relevant
- Try a query about the document's main topic → top results score **≥ 0.5**
- Try a completely unrelated query (e.g. "pizza recipe") → all scores stay **< 0.3**
- The gap between on-topic and off-topic queries is the evidence that
  the model genuinely understands meaning, not just keyword overlap.

**Model info:**
- `nomic-embed-text-v1.5` — 137M parameters, 768-dim embeddings, 8192-token context
- Task prefixes applied automatically (`search_document:` / `search_query:`)
- Runs entirely on local CPU — no OpenAI, no Google, no API keys
"""
            )
    else:
        st.markdown(
            "💡 **Try queries like:**\n"
            "- *What is the main conclusion?*\n"
            "- *How is the data collected?*\n"
            "- *What are the limitations?*"
        )
