import spacy
from typing import List, Dict, Any

nlp = spacy.load("en_core_web_sm")


def chunk_document_text(text: str, chunk_size: int = 260, overlap: int = 40) -> List[str]:
    """Splits document text into overlapping word windows preserving readability."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


def chunk_turn_pair(user_msg: str, assistant_msg: str, max_words: int = 250) -> List[str]:
    """
    Chunks a single (User + Assistant) turn pair into unbroken paragraphs.
    Each paragraph keeps the User question header so retrieved chunks never lose context.
    """
    header = f"User: {user_msg.strip()}"
    paragraphs = [p.strip() for p in assistant_msg.split("\n\n") if p.strip()]

    if not paragraphs:
        return [f"{header}\n\nAssistant: {assistant_msg.strip()}"]

    chunks = []
    current_paras = []
    current_words = len(header.split())

    for p in paragraphs:
        p_words = len(p.split())
        if current_words + p_words > max_words and current_paras:
            body = "\n\n".join(current_paras)
            chunks.append(f"{header}\n\nAssistant: {body}")
            current_paras = [p]
            current_words = len(header.split()) + p_words
        else:
            current_paras.append(p)
            current_words += p_words

    if current_paras:
        body = "\n\n".join(current_paras)
        chunks.append(f"{header}\n\nAssistant: {body}")

    return chunks


def process_chunk_nlp(chunk_text_str: str) -> Dict[str, Any]:
    """Applies spaCy NLP for lemmas and entity metadata."""
    doc = nlp(chunk_text_str)

    lemmas = [
        token.lemma_.lower()
        for token in doc
        if not token.is_stop and not token.is_punct and token.is_alpha
    ]

    entities = {}
    for ent in doc.ents:
        entities.setdefault(ent.label_, [])
        if ent.text not in entities[ent.label_]:
            entities[ent.label_].append(ent.text)

    return {
        "raw_text": chunk_text_str,
        "lemmas": lemmas,
        "entities": entities
    }