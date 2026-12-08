import re
import importlib.resources
from typing import Dict, Any, Set
from symspellpy import SymSpell, Verbosity
from nlp_processor import nlp

# Initialize SymSpell once at startup (< 50 ms)
sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
_dict_path = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
sym_spell.load_dictionary(_dict_path, term_index=0, count_index=1)

# Domain terms that should never be "autocorrected"
DOMAIN_WHITELIST = {
    "rag", "llm", "nlp", "qdrant", "ollama", "spacy", "bm25", "qwen",
    "llama", "python", "tauri", "api", "json", "vector", "embeddings"
}
for term in DOMAIN_WHITELIST:
    sym_spell.create_dictionary_entry(term, 10000)

REFERENTIAL_PRONOUNS = {
    "it", "its", "they", "them", "their", "theirs",
    "he", "him", "his", "she", "her", "hers",
    "this", "that", "these", "those", "such", "one"
}

SHORT_FOLLOWUPS = {"why", "how", "when", "where", "who", "what", "explain", "elaborate", "continue"}


def register_known_terms(terms: Set[str]):
    """Prevents custom user names or project titles from being spell-corrected."""
    for t in terms:
        clean_t = t.strip().lower()
        if clean_t.isalpha() and len(clean_t) > 2:
            sym_spell.create_dictionary_entry(clean_t, 5000)


def analyze_and_clean_query(raw_query: str, has_history: bool = False) -> Dict[str, Any]:
    """
    Runs classical NLP pre-flight in ~2-5 ms:
    1. Cleans spelling errors while preserving proper nouns/names.
    2. Detects pure gibberish before hitting RAG/LLM.
    3. Flags whether coreference / ellipsis resolution is needed.
    """
    text = re.sub(r"\s+", " ", raw_query).strip()
    if not text or not any(c.isalnum() for c in text):
        return {"cleaned_text": text, "is_gibberish": True, "needs_context": False, "reason": "empty"}

    doc = nlp(text)
    corrected_parts = []
    alpha_count = 0
    unknown_count = 0

    for token in doc:
        word = token.text
        lower_word = word.lower()

        # Preserve punctuation, numbers, short tokens, and capitalized proper nouns mid-sentence
        if not token.is_alpha or len(word) <= 2 or (word[0].isupper() and token.i > 0):
            corrected_parts.append(token.text_with_ws)
            continue

        alpha_count += 1

        # Already a valid dictionary or domain word
        if lower_word in sym_spell.words or lower_word in REFERENTIAL_PRONOUNS or lower_word in SHORT_FOLLOWUPS:
            corrected_parts.append(token.text_with_ws)
            continue

        # Run SymSpell edit-distance lookup
        suggestions = sym_spell.lookup(lower_word, Verbosity.CLOSEST, max_edit_distance=2)
        if suggestions:
            best = suggestions[0].term
            if word.istitle():
                best = best.capitalize()
            corrected_parts.append(best + token.whitespace_)
        else:
            unknown_count += 1
            corrected_parts.append(token.text_with_ws)

    cleaned_text = "".join(corrected_parts).strip()

    # Gibberish check: majority of alphabetic words have no dictionary match within edit distance 2
    if alpha_count >= 1 and (unknown_count / alpha_count) >= 0.65:
        return {
            "cleaned_text": cleaned_text,
            "is_gibberish": True,
            "needs_context": False,
            "reason": "unrecognized_words"
        }

   # Gatekeeper check: Only trigger Tier-2 LLM rewrite if query lacks a clear noun subject
    # or is a short elliptical follow-up ("why", "how", "explain it").
    needs_context = False
    if has_history:
        clean_doc = nlp(cleaned_text)
        alpha_tokens = [t for t in clean_doc if t.is_alpha]
        lemmas_lower = {t.lower_ for t in alpha_tokens}
        has_noun_subject = any(t.pos_ in {"NOUN", "PROPN"} for t in clean_doc)
        has_pronoun = bool(lemmas_lower & REFERENTIAL_PRONOUNS)
        is_short_ellipsis = len(alpha_tokens) <= 3 and not has_noun_subject

        if is_short_ellipsis or lemmas_lower.issubset(SHORT_FOLLOWUPS) or (has_pronoun and not has_noun_subject):
            needs_context = True

    return {
        "cleaned_text": cleaned_text,
        "is_gibberish": False,
        "needs_context": needs_context,
        "reason": "ok"
    }
