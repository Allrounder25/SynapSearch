# SynapSearch — Local-First Hybrid NLP-RAG Engine

**SynapSearch** is a 100% offline, privacy-first command-line Retrieval-Augmented Generation (RAG) and semantic desktop search engine built with Python, Qdrant, spaCy, BM25, and local Ollama inference.


---

## Key Features

* **Dual-Rank Hybrid Retrieval (RRF):** Combines dense semantic vector search (`all-MiniLM-L6-v2` 384-d embeddings in **Qdrant**) with sparse lexical keyword search (**BM25Okapi** over `spaCy` lemmas) fused via **Reciprocal Rank Fusion ($k=60$)**.
* **Two-Tier NLP Query Pre-Flight:**
  * **Tier 1 (Deterministic Gate):** Uses `SymSpell` + `spaCy` Part-of-Speech (POS) tagging to fix typos and verify whether a query already contains a `NOUN`/`PROPN` subject—bypassing unnecessary LLM rewrites and saving ~4.1 seconds per turn.
  * **Tier 2 (Contextual Rewriter):** Invokes `qwen2.5:1.5b` (`temperature=0.0`, `num_predict=45`) only when bare pronouns (e.g., *"it"*, *"that"*) or short ellipses require conversational resolution.
* **Crash-Safe Incremental Indexing:** High-speed `os.scandir()` traversal with `(size, mtime)` registry diffing, deterministic **UUID5** chunk IDs for duplicate-free upserts, OS-level **PID** lock protection, and atomic `.tmp` + `os.replace()` state checkpoints.
* **Persistent Cross-Session Memory:** Automatically embeds and indexes every completed conversation turn so past discussions remain searchable alongside local `.pdf`, `.docx`, `.txt`, `.md`, and source code files.

---

## Project Architecture

```text
SynapSearch/
├── main.py                  # Interactive CLI entry point & session loop
├── requirements.txt         # Pinned Python dependencies
├── data/                    # Local runtime storage (git-ignored)
└── src/
    ├── chat_memory.py       # Cross-session conversation indexing & recall
    ├── debug_logger.py      # Per-turn latency & retrieval telemetry logger
    ├── evaluator.py         # Retrieval & pipeline evaluation utilities
    ├── file_loader.py       # Multi-format parser (PDF, DOCX, code, text)
    ├── folder_indexer.py    # Recursive scanner with incremental diffing
    ├── hybrid_retriever.py  # Dual-rank Qdrant + BM25 + RRF fusion engine
    ├── ingest.py            # Overlapping text chunking (800 chars / 120 overlap)
    ├── local_llm.py         # Ollama client (Tier-2 rewriter + streaming chat)
    ├── nlp_processor.py     # SentenceTransformer & spaCy lemmatization pipeline
    ├── query_cleaner.py     # SymSpell typo repair & spaCy POS Gatekeeper
    ├── state_manager.py     # Atomic JSON state checkpoints & PID lock guard
    └── vector_db.py         # Embedded Qdrant client & UUID5 point management