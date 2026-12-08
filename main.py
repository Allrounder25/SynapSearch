import sys
import os
import time
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from local_llm import get_installed_models, generate_local_response, rewrite_query_with_context
from chat_memory import save_chat_session, index_all_history, index_single_turn, load_known_entities
from query_cleaner import analyze_and_clean_query, register_known_terms
from hybrid_retriever import hybrid_search, refresh_bm25_index
from vector_db import init_qdrant_collection, close_qdrant
from debug_logger import save_turn_debug
from state_manager import (
    load_settings, save_settings, check_indexing_lock, clear_index_state
)
from folder_indexer import run_resumable_indexing, rollback_interrupted_job


def print_header():
    print("=" * 68)
    print("     LOCAL HYBRID NLP-RAG CHATBOT (Files + Memory + Clean CLI)")
    print("=" * 68)


def handle_pending_indexing_guard() -> bool:
    """
    Blocks chat if indexing is active in another terminal or was interrupted mid-way.
    Returns True if clear to proceed, False if user must wait.
    """
    lock = check_indexing_lock()
    mode = lock["mode"]
    st = lock["state"]

    if mode == "none":
        return True

    if mode == "active_other_terminal":
        print("\n" + "!" * 68)
        print(f"  [LOCKED] Another terminal (PID {st.get('pid')}) is currently indexing:")
        print(f"  Target   : {st.get('target_path')}")
        print(f"  Progress : {st.get('percent')}% ({st.get('processed_files')}/{st.get('total_files')} files)")
        print("  Chatbot is locked until indexing completes to prevent DB conflicts.")
        print("!" * 68)
        input("\nPress Enter to refresh menu...")
        return False

    if mode == "interrupted":
     print("\n" + "!" * 72)
     print(f"  [UNFINISHED INDEXING DETECTED] Stopped at {st.get('percent')}%")
     print(f"  Target   : {st.get('target_path')}")
     print(f"  Progress : {st.get('processed_files')}/{st.get('total_files')} files completed")
     print("  Chat is disabled until this indexing job finishes or is cancelled.")
     print("!" * 72)
     print("  y = Resume from checkpoint")
     print("  k = Cancel remaining files (KEEP already-indexed files in Vector DB)")
     print("  r = Cancel & ROLLBACK (DELETE already-indexed files from this job)")
     ans = input("\nSelect choice (y / k / r): ").strip().lower()
     if ans == "r":
         removed = rollback_interrupted_job()
         clear_index_state()
         print(f"Rolled back and deleted chunks for {removed} file(s) from Vector DB.")
         return True
     elif ans == "k":
         clear_index_state()
         print("Stopped remaining files; already-indexed files kept in Vector DB.")
         return True
     else:
         run_resumable_indexing(resume=True)
         register_known_terms(load_known_entities())
         return True

    return True


def main_menu():
    settings = load_settings()
    active_model = settings.get("active_model")
    debug_mode = settings.get("debug_mode", False)

    # Check if an earlier indexing job was interrupted before opening Qdrant
    lock = check_indexing_lock()
    # Prevent opening local Qdrant SQLite lock if another terminal is actively indexing
    startup_lock = check_indexing_lock()
    if startup_lock["mode"] == "active_other_terminal":
        st = startup_lock["state"]
        print("\n" + "!" * 68)
        print(f"  [LOCKED] Another terminal (PID {st.get('pid')}) is actively indexing:")
        print(f"  Target   : {st.get('target_path')}")
        print(f"  Progress : {st.get('percent')}% ({st.get('processed_files')}/{st.get('total_files')} files)")
        print("  Please wait for that terminal to finish before launching a new session.")
        print("!" * 68)
        return

    if lock["mode"] == "interrupted":
        handle_pending_indexing_guard()

    # Only initialize Qdrant if another terminal isn't actively holding the DB lock
    if check_indexing_lock()["mode"] == "none":
        init_qdrant_collection()
        refresh_bm25_index()
        register_known_terms(load_known_entities())

    while True:
        debug_label = "ON" if debug_mode else "OFF"
        lock_status = check_indexing_lock()
        lock_banner = ""
        if lock_status["mode"] == "active_other_terminal":
            lock_banner = f" [LOCKED: Indexing in other terminal {lock_status['state'].get('percent')}%]"
        elif lock_status["mode"] == "interrupted":
            lock_banner = f" [PAUSED INDEXING: {lock_status['state'].get('percent')}%]"

        print_header()
        print(f"Selected Local Model : [{active_model or 'None Selected'}]")
        print(f"Debug Mode           : [{debug_label}]{lock_banner}")
        print("-" * 68)
        print("1. Select / Change Local Ollama Model")
        print("2. Start New Chat Session (with Hybrid NLP-RAG Memory)")
        print("3. Index Folder / Disk into Vector DB (with File Type Filter)")
        print("4. Re-Index Past Conversation Memory into Vector DB")
        print(f"5. Toggle Debug Mode (Currently: {debug_label})")
        print("6. Exit")
        print("-" * 68)

        choice = input("Enter option (1-6): ").strip()

        if choice == "1":
            models = get_installed_models()
            if not models:
                print("No local models found! Make sure Ollama is running (`ollama serve`).")
                input("\nPress Enter to return...")
                continue

            print("\nAvailable Local Models:")
            for idx, m in enumerate(models, 1):
                print(f"  {idx}. {m}")

            try:
                m_idx = int(input("\nSelect model number: ")) - 1
                if 0 <= m_idx < len(models):
                    active_model = models[m_idx]
                    settings["active_model"] = active_model
                    save_settings(settings)
                    print(f"\nModel saved and set to: {active_model}")
                else:
                    print("Invalid selection.")
            except ValueError:
                print("Invalid input.")
            input("\nPress Enter to continue...")

        elif choice == "2":
            if not handle_pending_indexing_guard():
                continue
            if not active_model:
                print("\nPlease select a model first (Option 1)!")
                input("\nPress Enter to continue...")
                continue
            start_chat_loop(active_model, debug_mode)

        elif choice == "3":
            lock = check_indexing_lock()
            if lock["mode"] == "active_other_terminal":
                handle_pending_indexing_guard()
                continue
            elif lock["mode"] == "interrupted":
                run_resumable_indexing(resume=True)
            else:
                run_resumable_indexing(resume=False)
            register_known_terms(load_known_entities())
            input("\nPress Enter to continue...")

        elif choice == "4":
            if not handle_pending_indexing_guard():
                continue
            print("\nRe-indexing conversation histories from 'data/conversations'...")
            count = index_all_history()
            register_known_terms(load_known_entities())
            print(f"Indexed {count} unbroken paragraph chunk(s) into Qdrant + BM25!")
            input("\nPress Enter to continue...")

        elif choice == "5":
            debug_mode = not debug_mode
            settings["debug_mode"] = debug_mode
            save_settings(settings)
            print(f"\nDebug Mode saved as {'ON' if debug_mode else 'OFF'}.")
            input("\nPress Enter to continue...")

        elif choice.lower() in ["6", "exit", "quit"]:
            print("\nClosing database connections...")
            try:
                close_qdrant()
            except Exception:
                pass
            print("Goodbye!")
            break
        else:
            print("Invalid option. Try again.")


def start_chat_loop(model_name: str, debug_mode: bool):
    session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    chat_history = []
    turn_index = 0

    print("\n" + "=" * 68)
    print(f"  CHAT SESSION STARTED [{model_name}] | DEBUG: {'ON' if debug_mode else 'OFF'}")
    print("  Type 'exit' or 'menu' to end conversation.")
    print("=" * 68 + "\n")

    while True:
        user_input = input("You > ").strip()
        if not user_input:
            continue

        if user_input.lower() in ["exit", "menu"]:
            save_chat_session(session_id, chat_history)
            print("Session saved cleanly.")
            input("\nPress Enter to return to main menu...")
            break

        if user_input.lower() == "/new":
            save_chat_session(session_id, chat_history)
            session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            chat_history = []
            turn_index = 0
            print(f"  [Session] Saved previous chat and started fresh session: {session_id}\n")
            continue

        if user_input.lower() == "/sources":
            locs = load_settings().get("indexed_locations", [])
            if not locs:
                print("  [Sources] No folders indexed yet (use Menu Option 3).\n")
            else:
                print("  [Indexed Folder Sources]")
                for idx, loc in enumerate(locs, 1):
                    print(f"    {idx}. {loc['path']} ({loc.get('files_indexed', 0)} files, {loc.get('chunks_indexed', 0)} chunks)")
                print()
            continue

        t_turn_start = time.perf_counter()

        # 1. Tier-1 Fast Classical NLP Cleaning & Gatekeeper
        t0 = time.perf_counter()
        nlp_check = analyze_and_clean_query(user_input, has_history=bool(chat_history))
        tier1_ms = round((time.perf_counter() - t0) * 1000, 2)

        if nlp_check["is_gibberish"]:
            print("  [NLP Filter] Input looks unclear or contains unrecognized text. Please rephrase.\n")
            continue

        cleaned_query = nlp_check["cleaned_text"]
        if cleaned_query.lower() != user_input.lower():
            print(f"  [Spell Fix] '{cleaned_query}'")

        # 2. Tier-2 Conditional Context Resolver
        t0 = time.perf_counter()
        if nlp_check["needs_context"]:
            print("  [Context Gate] Ambiguous/pronoun follow-up detected. Resolving...")
            resolved_query = rewrite_query_with_context(model_name, cleaned_query, chat_history)
            print(f"  [Resolved Query] '{resolved_query}'")
        else:
            resolved_query = cleaned_query
        tier2_ms = round((time.perf_counter() - t0) * 1000, 2) if nlp_check["needs_context"] else 0.0

        # 3. Hybrid RAG Search across ALL conversation paragraphs & indexed files
        t0 = time.perf_counter()
        hits = hybrid_search(resolved_query, top_k=3)
        rag_ms = round((time.perf_counter() - t0) * 1000, 2)
        memory_passages = [h["text"] for h in hits if "text" in h]

        if memory_passages:
            file_hits = sum(1 for h in hits if h.get("source_type") == "file")
            chat_hits = len(hits) - file_hits
            print(f"  [Hybrid RAG] Retrieved {len(memory_passages)} chunk(s) ({file_hits} file, {chat_hits} chat).")
        else:
            print("  [Hybrid RAG] No prior matching memory or file content found.")

        # 4. Stream Grounded Response Live
        print("  [LLM] Generating response...")
        t0 = time.perf_counter()
        bot_response, llm_messages, ttft_ms = generate_local_response(
            model_name,
            resolved_query,
            chat_history,
            memory_passages,
            prefix_label=f"{model_name} > "
        )
        llm_total_ms = round((time.perf_counter() - t0) * 1000, 2)

        # 5. Save & Incrementally Index Turn Pair using resolved_query
        t0 = time.perf_counter()
        chat_history.append({
            "role": "user",
            "content": resolved_query,
            "raw_query": user_input,
            "cleaned_query": cleaned_query
        })
        chat_history.append({
            "role": "assistant",
            "content": bot_response
        })
        save_chat_session(session_id, chat_history)
        index_single_turn(session_id, turn_index, resolved_query, bot_response)
        index_ms = round((time.perf_counter() - t0) * 1000, 2)

        total_turn_ms = round((time.perf_counter() - t_turn_start) * 1000, 2)

        # 6. Write Debug File if Enabled
        if debug_mode:
            timings_ms = {
                "tier1_nlp_clean_ms": tier1_ms,
                "tier2_context_rewrite_ms": tier2_ms,
                "rag_retrieval_ms": rag_ms,
                "llm_ttft_ms": ttft_ms,
                "llm_total_generation_ms": llm_total_ms,
                "save_and_index_ms": index_ms,
                "total_turn_ms": total_turn_ms
            }
            debug_path = save_turn_debug(
                session_id=session_id,
                turn_index=turn_index,
                model_name=model_name,
                raw_query=user_input,
                cleaned_query=cleaned_query,
                context_gate_triggered=nlp_check["needs_context"],
                rag_query=resolved_query,
                rag_hits=hits,
                llm_messages=llm_messages,
                llm_output=bot_response,
                timings_ms=timings_ms
            )
            print(f"  [Debug] Logged turn {turn_index} ({total_turn_ms} ms) -> {debug_path}\n")

        turn_index += 1


if __name__ == "__main__":
    try:
        main_menu()
    except KeyboardInterrupt:
        print("\n\n[Interrupted] Checkpoint & settings preserved. Closing database safely...")
    finally:
        try:
            close_qdrant()
        except Exception:
            pass