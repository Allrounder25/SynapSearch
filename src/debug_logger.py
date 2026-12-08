import os
import json
from datetime import datetime
from typing import Dict, Any, List

DEBUG_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "debug")


def ensure_debug_dir():
    os.makedirs(DEBUG_DIR, exist_ok=True)


def save_turn_debug(
    session_id: str,
    turn_index: int,
    model_name: str,
    raw_query: str,
    cleaned_query: str,
    context_gate_triggered: bool,
    rag_query: str,
    rag_hits: List[Dict[str, Any]],
    llm_messages: List[Dict[str, Any]],
    llm_output: str,
    timings_ms: Dict[str, float]
) -> str:
    """Appends a structured, timestamped turn trace with IDs and timings to a JSON debug file."""
    ensure_debug_dir()
    file_path = os.path.join(DEBUG_DIR, f"debug_{session_id}.json")

    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            debug_data = json.load(f)
    else:
        debug_data = {
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
            "model": model_name,
            "turns": []
        }

    formatted_hits = [
        {
            "rank": idx + 1,
            "chunk_key": hit.get("chunk_key", "unknown"),
            "source_session_id": hit.get("session_id", "unknown"),
            "source_turn_index": hit.get("turn_index", -1),
            "vector_score": hit.get("vector_score", 0.0),
            "bm25_score": hit.get("bm25_score", 0.0),
            "rrf_score": hit.get("rrf_score", 0.0),
            "text": hit.get("text", "")
        }
        for idx, hit in enumerate(rag_hits)
    ]

    turn_record = {
        "turn_id": f"{session_id}_t{turn_index}",
        "turn_index": turn_index,
        "timestamp": datetime.now().isoformat(),
        "timings_ms": timings_ms,
        "queries": {
            "1_raw_user_query": raw_query,
            "2_spell_cleaned_query": cleaned_query,
            "3_context_gate_triggered": context_gate_triggered,
            "4_final_query_sent_to_rag_and_llm": rag_query
        },
        "history_saved": {
            "raw_user_query_archived": raw_query,
            "indexed_content_for_rag_and_llm": rag_query
        },
        "rag": {
            "query_passed_to_rag": rag_query,
            "retrieved_count": len(formatted_hits),
            "retrieved_chunks": formatted_hits
        },
        "llm": {
            "model": model_name,
            "messages_passed_to_llm": llm_messages,
            "llm_output": llm_output
        }
    }

    debug_data["turns"].append(turn_record)

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(debug_data, f, indent=2, ensure_ascii=False)

    return file_path