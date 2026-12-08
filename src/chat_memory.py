import os
import json
from datetime import datetime
from typing import List, Dict, Set
from nlp_processor import chunk_turn_pair, process_chunk_nlp
from vector_db import init_qdrant_collection, upsert_conversation_chunks
from hybrid_retriever import refresh_bm25_index

CONV_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "conversations")


def ensure_conv_dir():
    os.makedirs(CONV_DIR, exist_ok=True)


def save_chat_session(session_id: str, history: list):
    ensure_conv_dir()
    file_path = os.path.join(CONV_DIR, f"{session_id}.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def index_single_turn(session_id: str, turn_index: int, user_msg: str, assistant_msg: str):
    """Indexes one completed (User + Assistant) turn immediately."""
    init_qdrant_collection()
    chunks = chunk_turn_pair(user_msg, assistant_msg)
    processed = []

    for sub_idx, text_chunk in enumerate(chunks):
        nlp_data = process_chunk_nlp(text_chunk)
        nlp_data["session_id"] = session_id
        nlp_data["turn_index"] = turn_index
        nlp_data["chunk_id"] = f"t{turn_index}_p{sub_idx}"
        nlp_data["timestamp"] = datetime.now().isoformat()
        processed.append(nlp_data)

    upsert_conversation_chunks(processed)
    refresh_bm25_index()


def index_all_history() -> int:
    ensure_conv_dir()
    init_qdrant_collection()

    files = [f for f in os.listdir(CONV_DIR) if f.endswith(".json")]
    if not files:
        return 0

    all_chunks = []
    for file_name in files:
        session_id = file_name.replace(".json", "")
        with open(os.path.join(CONV_DIR, file_name), "r", encoding="utf-8") as f:
            history = json.load(f)

        # Group into User -> Assistant pairs
        turn_idx = 0
        i = 0
        while i < len(history):
            if history[i].get("role") == "user":
                user_msg = history[i].get("content", "")
                assistant_msg = ""
                if i + 1 < len(history) and history[i + 1].get("role") == "assistant":
                    assistant_msg = history[i + 1].get("content", "")
                    i += 2
                else:
                    i += 1

                chunks = chunk_turn_pair(user_msg, assistant_msg)
                for sub_idx, text_chunk in enumerate(chunks):
                    nlp_data = process_chunk_nlp(text_chunk)
                    nlp_data["session_id"] = session_id
                    nlp_data["turn_index"] = turn_idx
                    nlp_data["chunk_id"] = f"t{turn_idx}_p{sub_idx}"
                    nlp_data["timestamp"] = datetime.now().isoformat()
                    all_chunks.append(nlp_data)
                turn_idx += 1
            else:
                i += 1

    if all_chunks:
        upsert_conversation_chunks(all_chunks)
        refresh_bm25_index()

    return len(all_chunks)


def load_known_entities() -> Set[str]:
    """Collects proper nouns/entities from stored logs to protect from spellcheck."""
    from vector_db import scroll_all_chunks
    known = set()
    for doc in scroll_all_chunks():
        for ent_list in doc.get("entities", {}).values():
            for ent in ent_list:
                for token in ent.split():
                    known.add(token)
    return known