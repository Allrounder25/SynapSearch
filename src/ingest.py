import os
from file_loader import load_documents_from_directory
from nlp_processor import chunk_text, process_chunk_nlp
from vector_db import init_qdrant_collection, upsert_chunks_to_qdrant

def ingest_folder(folder_path: str):
    print(f"\n=== Step 1: Reading Files from '{folder_path}' ===")
    documents = load_documents_from_directory(folder_path)
    
    if not documents:
        print("No valid documents found to ingest.")
        return

    print("\n=== Step 2: Chunking & Running spaCy NLP Pipeline ===")
    all_processed_chunks = []
    
    for doc in documents:
        # Split document into chunks
        chunks = chunk_text(doc["content"])
        
        for c in chunks:
            nlp_data = process_chunk_nlp(c)
            # Attach source file metadata to chunk
            nlp_data["file_name"] = doc["file_name"]
            nlp_data["file_path"] = doc["file_path"]
            nlp_data["extension"] = doc["extension"]
            all_processed_chunks.append(nlp_data)

    print(f"Total chunks created across all files: {len(all_processed_chunks)}")

    print("\n=== Step 3: Indexing Vectors into Qdrant DB ===")
    init_qdrant_collection()
    upsert_chunks_to_qdrant(all_processed_chunks)
    print("\n=== Folder Ingestion Complete! ===")

if __name__ == "__main__":
    # Test with default data/raw folder
    default_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    
    # Or specify any custom directory path on your PC:
    # default_dir = r"C:\Users\YourName\Documents\Notes"
    
    ingest_folder(default_dir)