import os
import uuid
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchAny
from typing import List, Dict, Any

COLLECTION_NAME = "chat_history_rag"

try:
    embedder = SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
except Exception:
    embedder = SentenceTransformer("all-MiniLM-L6-v2")

db_path = os.path.join(os.path.dirname(__file__), "..", "data", "qdrant_db")
client = QdrantClient(path=db_path)


def init_qdrant_collection():
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE)
        )


def upsert_conversation_chunks(processed_chunks: List[Dict[str, Any]]):
    if not processed_chunks:
        return

    texts = [item["raw_text"] for item in processed_chunks]
    dense_vectors = embedder.encode(texts, show_progress_bar=False).tolist()

    points = []
    for item, dense_vector in zip(processed_chunks, dense_vectors):
        unique_key = item.get(
            "chunk_key",
            f"{item.get('session_id', 'default')}_{item.get('chunk_id', 0)}"
        )
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, unique_key))

        payload = {
            "chunk_key": unique_key,
            "source_type": item.get("source_type", "conversation"),
            "text": item["raw_text"],
            "lemmas": item["lemmas"],
            "entities": item["entities"],
            "session_id": item.get("session_id", "default_session"),
            "turn_index": item.get("turn_index", 0),
            "file_name": item.get("file_name", ""),
            "file_path": item.get("file_path", ""),
            "folder_path": item.get("folder_path", ""),
            "extension": item.get("extension", ""),
            "timestamp": item.get("timestamp", "")
        }

        points.append(PointStruct(id=point_id, vector=dense_vector, payload=payload))

    client.upsert(collection_name=COLLECTION_NAME, points=points)


def search_vectors(query_text: str, top_k: int = 8) -> List[Dict[str, Any]]:
    query_vector = embedder.encode(query_text).tolist()

    if hasattr(client, "query_points"):
        response = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k
        )
        return [{"score": p.score, **p.payload} for p in response.points]
    else:
        results = client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_vector,
            limit=top_k
        )
        return [{"score": h.score, **h.payload} for h in results]


def scroll_all_chunks(batch_size: int = 1000) -> List[Dict[str, Any]]:
    """Loads all stored chunk payloads with pagination for in-memory BM25 indexing."""
    init_qdrant_collection()
    all_payloads: List[Dict[str, Any]] = []
    offset = None

    while True:
        records, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        for r in records:
            if r.payload:
                all_payloads.append(r.payload)
        if offset is None:
            break

    return all_payloads

def delete_chunks_by_file_paths(file_paths: List[str]):
    """Deletes indexed chunks belonging to specific file paths (used for cancel rollback)."""
    if not file_paths:
        return
    init_qdrant_collection()
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[
                FieldCondition(
                    key="file_path",
                    match=MatchAny(any=file_paths)
                )
            ]
        )
    )

def close_qdrant():
    client.close()