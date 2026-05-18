import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet
from nltk import pos_tag

from language_utils import detect_language, is_arabic

# Initialize lemmatizer once (reused across all calls)
lemmatizer = WordNetLemmatizer()


def _get_wordnet_pos(treebank_tag: str) -> str:
    """
    Convert a Penn Treebank POS tag to a WordNet POS tag.
    This helps the lemmatizer know whether a word is a verb, noun, etc.
    e.g. 'running' as a VERB → 'run',  but 'running' as a NOUN → 'running'
    """
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # default to noun


def clean_text(text: str) -> str:
    """
    Clean raw extracted text before tokenizing.
    For Arabic text, preserves Arabic characters and punctuation.
    For English, removes noise and special characters.
    """
    if is_arabic(text):
        return _clean_arabic(text)
    return _clean_english(text)


def _clean_english(text: str) -> str:
    """Clean English/Latin text."""
    # Replace newlines and tabs with a space
    text = re.sub(r'[\n\t\r]+', ' ', text)
    # Remove special characters and punctuation — keep letters, digits, basic punctuation
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\;\:\-\'\"]', ' ', text)
    # Remove standalone numbers (e.g. page numbers, figure labels like "Fig. 3")
    text = re.sub(r'\b\d+\b', ' ', text)
    # Collapse multiple spaces into one
    text = re.sub(r' +', ' ', text)
    return text.strip()


def _clean_arabic(text: str) -> str:
    """Clean Arabic text — preserves Arabic script and Arabic punctuation."""
    # Replace newlines with space
    text = re.sub(r'[\n\t\r]+', ' ', text)
    # Keep Arabic characters, Arabic punctuation (؟ ، ؛), digits, and spaces
    text = re.sub(
        r'[^\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF'
        r'\s\.\!\?\،\؟\؛\:\-0-9a-zA-Z]',
        ' ', text
    )
    text = re.sub(r' +', ' ', text)
    return text.strip()


def _split_arabic_sentences(text: str) -> list[str]:
    """
    Split Arabic text into sentences using Arabic-aware boundaries.
    Arabic uses ؟ (question), ؛ (semicolon), ، (comma), and . as boundaries.
    We split on strong boundaries only: . ! ? ؟ and newlines.
    """
    # Split on sentence-ending punctuation
    parts = re.split(r'[.!?؟]\s*', text)
    return [p.strip() for p in parts if p.strip() and len(p.strip()) > 10]


def lemmatize_sentence(sentence: str) -> str:
    """
    Lemmatize all words in a sentence using POS-aware lemmatization.

    POS tagging tells the lemmatizer the grammatical role of each word
    so it reduces words to their correct base form:
      - "running" (verb)  → "run"
      - "better"  (adj)   → "good"
      - "studies" (noun)  → "study"
      - "studies" (verb)  → "study"

    The original sentence structure is preserved (words rejoined with spaces).

    Args:
        sentence: A single sentence string.

    Returns:
        The same sentence with all words lemmatized.
    """
    words = word_tokenize(sentence)
    pos_tags = pos_tag(words)  # e.g. [("running", "VBG"), ("fast", "RB")]

    lemmatized_words = [
        lemmatizer.lemmatize(word, _get_wordnet_pos(tag))
        for word, tag in pos_tags
    ]

    return " ".join(lemmatized_words)


def _has_verb(sentence: str) -> bool:
    """
    Return True if the sentence contains at least one verb.

    Why: Length-only filtering misses semantically incomplete fragments
    like "Figure 2", "Page 8", "2024" — these pass a 10-char length
    threshold but carry no propositional content.
    A sentence with a verb is almost certainly a complete clause.

    Uses NLTK POS tags: VB, VBD, VBG, VBN, VBP, VBZ = verb forms.
    """
    try:
        tokens = word_tokenize(sentence)
        tags = pos_tag(tokens)
        return any(tag.startswith("VB") for _, tag in tags)
    except Exception:
        return True  # on any error, don't filter out the sentence


def split_into_sentences(text: str) -> list[str]:
    """
    Clean, tokenize, and lemmatize a block of text into sentences.

    For English:
      1. clean_text()         → remove noise, special chars, page numbers
      2. sent_tokenize()      → NLTK English sentence splitter
      3. lemmatize_sentence() → reduce words to base form
      4. length filter        → drop very short/empty results

    For Arabic:
      1. _clean_arabic()            → preserve Arabic chars/punctuation
      2. _split_arabic_sentences()  → Arabic-aware boundary splitting
      3. length filter              → drop very short fragments
      (No lemmatization — Arabic morphology needs a dedicated Arabic stemmer)

    Args:
        text: Raw text string.

    Returns:
        A list of cleaned sentence strings.
    """
    lang = detect_language(text)

    if lang == "arabic":
        cleaned = _clean_arabic(text)
        return _split_arabic_sentences(cleaned)

    # English path
    cleaned = _clean_english(text)
    raw_sentences = sent_tokenize(cleaned)

    processed_sentences = []
    for sentence in raw_sentences:
        sentence = sentence.strip()
        if len(sentence) <= 10:
            continue  # skip very short fragments
        # Semantic filter: skip sentences with no verb (incomplete clauses).
        # This catches noise like "Figure 2", "Page 8", "Abstract", "2024"
        # that survive the length check but have no propositional content.
        if not _has_verb(sentence):
            continue
        lemmatized = lemmatize_sentence(sentence)
        processed_sentences.append(lemmatized)

    return processed_sentences
