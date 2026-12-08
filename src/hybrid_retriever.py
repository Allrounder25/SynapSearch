from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
from nlp_processor import nlp
from vector_db import search_vectors, scroll_all_chunks

_bm25_index = None
_bm25_docs: List[Dict[str, Any]] = []


def refresh_bm25_index():
    global _bm25_index, _bm25_docs
    _bm25_docs = scroll_all_chunks()
    if not _bm25_docs:
        _bm25_index = None
        return 0

    tokenized_corpus = [doc.get("lemmas", []) for doc in _bm25_docs]
    _bm25_index = BM25Okapi(tokenized_corpus)
    return len(_bm25_docs)


def hybrid_search(query_text: str, top_k: int = 4, min_vector_score: float = 0.22) -> List[Dict[str, Any]]:
    global _bm25_index, _bm25_docs
    if _bm25_index is None:
        refresh_bm25_index()

    if not _bm25_docs:
        return []

    vector_hits = search_vectors(query_text, top_k=top_k * 2)

    query_doc = nlp(query_text)
    query_lemmas = [
        t.lemma_.lower() for t in query_doc
        if not t.is_stop and not t.is_punct and t.is_alpha
    ]

    bm25_ranked = []
    if query_lemmas and _bm25_index is not None:
        scores = _bm25_index.get_scores(query_lemmas)
        scored_docs = []
        for i in range(len(_bm25_docs)):
            if scores[i] > 0:
                doc_copy = dict(_bm25_docs[i])
                doc_copy["bm25_score"] = round(float(scores[i]), 4)
                scored_docs.append((doc_copy, scores[i]))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        bm25_ranked = [doc for doc, _ in scored_docs[:top_k * 2]]

    k_rrf = 60
    fused_scores: Dict[str, float] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        if hit.get("score", 0.0) < min_vector_score and not bm25_ranked:
            continue
        key = hit.get("chunk_key", hit.get("text", "")[:60])
        entry = dict(hit)
        entry["vector_score"] = round(float(hit.get("score", 0.0)), 4)
        doc_map[key] = entry
        fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (k_rrf + rank))

    for rank, hit in enumerate(bm25_ranked, start=1):
        key = hit.get("chunk_key", hit.get("text", "")[:60])
        if key not in doc_map:
            doc_map[key] = dict(hit)
        doc_map[key]["bm25_score"] = hit.get("bm25_score", 0.0)
        fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (k_rrf + rank))

    ranked_keys = sorted(fused_scores.keys(), key=lambda k: fused_scores[k], reverse=True)
    results = []
    for k in ranked_keys[:top_k]:
        item = doc_map[k]
        item["rrf_score"] = round(fused_scores[k], 6)
        results.append(item)
    return results