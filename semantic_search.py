"""
semantic_search.py
──────────────────
Semantic search over document sentences using the
``nomic-embed-text-v1.5`` sentence-transformer model and cosine similarity.

Why sentence-transformers instead of TF-IDF for search?
────────────────────────────────────────────────────────
TF-IDF is keyword-based:
  "car"  vs  "automobile"  →  similarity = 0.0   (no shared tokens)

Sentence-transformers encode *meaning* into a dense vector:
  "car"  vs  "automobile"  →  similarity ≈ 0.85  (semantically close)

This lets users search with natural language queries like
"What are the risks of AI?" and find relevant passages even when
the document uses different wording.

Model: nomic-ai/nomic-embed-text-v1.5
  • 137 M parameters
  • 768-dimensional embeddings (vs 384 in all-MiniLM-L6-v2)
  • 8192-token context window (vs 256) — handles long document sentences
  • Higher MTEB benchmark scores than all-MiniLM-L6-v2
  • Requires trust_remote_code=True (uses custom Nomic rotary attention)
  • Task prefixes required for best results:
      documents → prefix "search_document: "
      queries   → prefix "search_query: "
  • Downloaded once to ~/.cache/huggingface/ and reused automatically
  • ~270 MB download (one-time)

Pipeline
────────
    document sentences (list[str])
           │  prefixed with "search_document: "
           ▼
    SentenceTransformer.encode()  →  sentence_embeddings  shape (N, 768)
           │
    user query string
           │  prefixed with "search_query: "
           ▼
    SentenceTransformer.encode()  →  query_embedding      shape (1, 768)
           │
           ▼
    cosine_similarity(query, sentence_embeddings)  →  scores  shape (N,)
           │
           ▼
    top-k sentences ranked by score

Public API
──────────
    SemanticSearchEngine              — stateful class (embed once, search many)
        .index(sentences)             — encode and store sentence embeddings
        .search(query, top_k)         — return ranked SearchResult list
        .is_indexed                   — True if index is ready

    search_once(sentences, query, top_k)  — convenience one-shot function

    SearchResult (TypedDict)
        sentence   str    original sentence text
        score      float  cosine similarity (0–1)
        index      int    position in the original sentence list
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ── model ─────────────────────────────────────────────────────────────────────

MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"

# Task prefixes required by nomic-embed-text-v1.5 for best retrieval quality.
# The model was trained with these prefixes to distinguish document vs query context.
_DOC_PREFIX   = "search_document: "
_QUERY_PREFIX = "search_query: "

# ── result type ───────────────────────────────────────────────────────────────

class SearchResult(TypedDict):
    sentence: str    # the matching sentence
    score:    float  # cosine similarity score  (0.0 – 1.0)
    index:    int    # original position in the sentence list


# ── engine class ──────────────────────────────────────────────────────────────

class SemanticSearchEngine:
    """
    Stateful semantic search engine.

    Typical usage in a Streamlit app:

        # Once per uploaded file (cache with @st.cache_resource)
        engine = SemanticSearchEngine()
        engine.index(sentences)

        # On every search query
        results = engine.search(query, top_k=5)

    Caching the engine object means embeddings are computed only once
    per document, no matter how many queries the user runs.
    """

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """
        Load the sentence-transformer model.

        The model is downloaded on first use and cached locally by
        HuggingFace at ~/.cache/huggingface/. Subsequent loads are instant.

        Args:
            model_name: HuggingFace model identifier.
        """
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        self._sentences: list[str] = []
        self._embeddings: np.ndarray | None = None   # shape (N, 768)

    # ── lazy model loading ────────────────────────────────────────────

    def _get_model(self) -> SentenceTransformer:
        """Load the model on first access (lazy initialisation)."""
        if self._model is None:
            self._model = SentenceTransformer(
                self._model_name,
                trust_remote_code=True,   # required by nomic-embed-text-v1.5
            )
        return self._model

    # ── public interface ──────────────────────────────────────────────

    @property
    def is_indexed(self) -> bool:
        """True if sentences have been encoded and the index is ready."""
        return self._embeddings is not None and len(self._sentences) > 0

    def index(self, sentences: list[str], show_progress: bool = False) -> None:
        """
        Encode all sentences and store their embeddings.

        Call this once per document. For large documents (1000+ sentences)
        this may take a few seconds on CPU — set show_progress=True to
        display a tqdm progress bar.

        Args:
            sentences:     List of sentence strings from sentence_tokenizer.
            show_progress: Show tqdm bar during encoding (default False).
        """
        if not sentences:
            raise ValueError("index(): received an empty sentence list.")

        model = self._get_model()

        # nomic-embed-text-v1.5 requires a "search_document: " prefix on all
        # document sentences for correct retrieval-mode embeddings.
        prefixed = [_DOC_PREFIX + s for s in sentences]

        # encode() returns a numpy array of shape (len(sentences), embedding_dim)
        # convert_to_numpy=True ensures we always get np.ndarray (not a tensor)
        self._embeddings = model.encode(
            prefixed,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
            batch_size=64,              # process 64 sentences at a time
            normalize_embeddings=True,  # L2-normalise → dot product == cosine sim
        )
        self._sentences = sentences

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        """
        Search for the top-k most semantically similar sentences.

        Args:
            query:     Natural language search query.
            top_k:     Maximum number of results to return (default 5).
            min_score: Only return results with score ≥ this value (default 0.0).
                       Useful to filter out low-confidence matches.

        Returns:
            List of SearchResult dicts, sorted by score descending.

        Raises:
            RuntimeError: if index() has not been called yet.
        """
        if not self.is_indexed:
            raise RuntimeError(
                "search(): call index(sentences) before searching."
            )

        query = query.strip()
        if not query:
            return []

        model = self._get_model()

        # Encode the query as a single embedding vector.
        # nomic-embed-text-v1.5 requires a "search_query: " prefix on queries.
        # normalize_embeddings=True matches the normalisation used during indexing.
        query_embedding = model.encode(
            [_QUERY_PREFIX + query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )  # shape (1, 768)

        # Cosine similarity between query and every sentence
        # Because both are L2-normalised, this equals the dot product
        scores = cosine_similarity(query_embedding, self._embeddings)[0]  # shape (N,)

        # Rank by score descending
        ranked_indices = np.argsort(scores)[::-1]

        results: list[SearchResult] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score < min_score:
                break           # array is sorted — no point continuing
            results.append(SearchResult(
                sentence = self._sentences[idx],
                score    = round(score, 4),
                index    = int(idx),
            ))
            if len(results) >= top_k:
                break

        return results

    def __repr__(self) -> str:
        status = (
            f"indexed={len(self._sentences)} sentences"
            if self.is_indexed
            else "not indexed"
        )
        return f"SemanticSearchEngine(model='{self._model_name}', {status})"


# ── convenience one-shot function ────────────────────────────────────────────

def search_once(
    sentences: list[str],
    query: str,
    top_k: int = 5,
    min_score: float = 0.0,
    model_name: str = MODEL_NAME,
) -> list[SearchResult]:
    """
    Encode sentences, run a single query, and return results.

    Useful for scripts and tests. For interactive apps where the user
    runs many queries on the same document, use SemanticSearchEngine
    directly so embeddings are computed only once.

    Args:
        sentences:  List of sentence strings.
        query:      Natural language search query.
        top_k:      Max results to return.
        min_score:  Minimum cosine similarity threshold.
        model_name: HuggingFace model identifier.

    Returns:
        List of SearchResult dicts, sorted by score descending.
    """
    engine = SemanticSearchEngine(model_name=model_name)
    engine.index(sentences, show_progress=False)
    return engine.search(query, top_k=top_k, min_score=min_score)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from file_handler       import handle_file
    from sentence_tokenizer import split_into_sentences

    if len(sys.argv) < 3:
        print("Usage: python semantic_search.py <file.pdf|file.docx> \"<query>\" [top_k]")
        print('Example: python semantic_search.py doc-1.pdf "what is machine learning" 5')
        sys.exit(1)

    file_path = sys.argv[1]
    query     = sys.argv[2]
    top_k     = int(sys.argv[3]) if len(sys.argv) > 3 else 5

    print(f"\n📄 File  : {file_path}")
    print(f"🔍 Query : {query}")
    print(f"🔢 Top-K : {top_k}\n")

    # ── extract & preprocess ─────────────────────────────────────────
    result    = handle_file(file_path)
    sentences = split_into_sentences(result["plain_text"])
    print(f"✅ Sentences indexed: {len(sentences)}\n")

    # ── build index ──────────────────────────────────────────────────
    engine = SemanticSearchEngine()
    print("⚙️  Encoding sentences (first run downloads the model ~270 MB)…")
    engine.index(sentences, show_progress=True)
    print(f"✅ Index ready — {engine}\n")

    # ── search ───────────────────────────────────────────────────────
    results = engine.search(query, top_k=top_k)

    print("─" * 64)
    print(f"🔎 Top {len(results)} results for: \"{query}\"")
    print("─" * 64)

    if not results:
        print("  (No results found)")
    else:
        for rank, r in enumerate(results, 1):
            bar_len = int(r["score"] * 20)
            bar     = "█" * bar_len + "░" * (20 - bar_len)
            print(f"\n  #{rank}  score={r['score']:.4f}  [{bar}]  sentence #{r['index'] + 1}")
            print(f"  {r['sentence']}")
