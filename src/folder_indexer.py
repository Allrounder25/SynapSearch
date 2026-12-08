import os
import sys
import time
import shutil
from datetime import datetime
from typing import Dict, Any, List, Set

from file_loader import SUPPORTED_EXTENSIONS, read_pdf_file, read_text_file
from nlp_processor import chunk_document_text, process_chunk_nlp
from vector_db import init_qdrant_collection, upsert_conversation_chunks, delete_chunks_by_file_paths
from hybrid_retriever import refresh_bm25_index
from state_manager import (
    save_index_state, load_index_state, load_settings,
    record_indexed_location, get_indexed_file_registry, update_indexed_file_registry
)

if os.name == "nt":
    os.system("")

GREEN = "\033[92m"
DIM = "\033[90m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
RESET = "\033[0m"

SKIP_DIRS = {
    "env", ".venv", "venv", "node_modules", ".git", "__pycache__",
    "$recycle.bin", "system volume information", "windows", "program files", "program files (x86)"
}


def format_bytes(num_bytes: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if num_bytes < 1024.0:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.2f} PB"


def format_duration(seconds: float) -> str:
    if seconds < 0 or seconds > 86400 * 7:
        return "calculating..."
    sec = int(round(seconds))
    hrs, rem = divmod(sec, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    return f"{mins:02d}m {secs:02d}s"


def fast_scan_directory(root_path: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    total_folders = 0
    total_files = 0
    total_bytes = 0
    ext_stats: Dict[str, Dict[str, Any]] = {}
    all_files: List[Dict[str, Any]] = []

    stack = [os.path.abspath(root_path)]
    while stack:
        current_dir = stack.pop()
        try:
            with os.scandir(current_dir) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.lower() in SKIP_DIRS:
                                continue
                            total_folders += 1
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            st = entry.stat(follow_symlinks=False)
                            size = st.st_size
                            mtime = round(st.st_mtime, 2)
                            ext = os.path.splitext(entry.name)[1].lower() or "[no_ext]"

                            total_files += 1
                            total_bytes += size

                            if ext not in ext_stats:
                                ext_stats[ext] = {"count": 0, "bytes": 0}
                            ext_stats[ext]["count"] += 1
                            ext_stats[ext]["bytes"] += size

                            all_files.append({
                                "name": entry.name,
                                "path": entry.path,
                                "folder": current_dir,
                                "ext": ext,
                                "size": size,
                                "mtime": mtime
                            })
                    except (PermissionError, OSError):
                        continue
        except (PermissionError, OSError):
            continue

    scan_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "root_path": os.path.abspath(root_path),
        "total_folders": total_folders,
        "total_files": total_files,
        "total_bytes": total_bytes,
        "ext_stats": ext_stats,
        "all_files": all_files,
        "scan_ms": scan_ms
    }


def select_file_types_interactive(scan_result: Dict[str, Any]) -> Set[str]:
    ext_stats = scan_result["ext_stats"]
    if not ext_stats:
        return set()

    sorted_exts = sorted(
        ext_stats.keys(),
        key=lambda e: (e not in SUPPORTED_EXTENSIONS, -ext_stats[e]["count"], e)
    )
    selected: Set[str] = {e for e in sorted_exts if e in SUPPORTED_EXTENSIONS}

    while True:
        print("\n" + "=" * 72)
        print(f"  SCAN SUMMARY: {scan_result['root_path']}")
        print(f"  Folders: {scan_result['total_folders']} | Files: {scan_result['total_files']} | Total Size: {format_bytes(scan_result['total_bytes'])} ({scan_result['scan_ms']} ms)")
        print("=" * 72)
        print(f"  {GREEN}GREEN = Supported & Pre-selected{RESET} | {DIM}GRAY = Parser not available yet{RESET}")
        print("  Enter numbers to select (e.g. 2) or negative to deselect (e.g. -2).")
        print("  Multiple allowed (e.g. '1 -3 4'). Enter '0' to CONFIRM.")
        print("-" * 72)

        for idx, ext in enumerate(sorted_exts, start=1):
            count = ext_stats[ext]["count"]
            size_str = format_bytes(ext_stats[ext]["bytes"])
            is_supported = ext in SUPPORTED_EXTENSIONS
            mark = "[x]" if ext in selected else "[ ]"

            if is_supported:
                print(f"  {GREEN}{idx:>2}. {mark} {ext:<10} | Found: {count:<6} | Size: {size_str}{RESET}")
            else:
                print(f"  {DIM}{idx:>2}. {mark} {ext:<10} | Found: {count:<6} | Size: {size_str} (unsupported){RESET}")

        print("-" * 72)
        sel_files = sum(ext_stats[e]["count"] for e in selected)
        sel_bytes = sum(ext_stats[e]["bytes"] for e in selected)
        print(f"  Currently Selected: {len(selected)} type(s) | {sel_files} file(s) | {format_bytes(sel_bytes)}")

        raw = input("\nSelection (numbers or 0 to confirm): ").strip()
        if not raw:
            continue

        tokens = raw.replace(",", " ").split()
        confirmed = False
        for tok in tokens:
            try:
                num = int(tok)
            except ValueError:
                print(f"  [!] Ignoring invalid input: '{tok}'")
                continue

            if num == 0:
                confirmed = True
                break

            abs_idx = abs(num) - 1
            if 0 <= abs_idx < len(sorted_exts):
                target_ext = sorted_exts[abs_idx]
                if num > 0:
                    if target_ext not in SUPPORTED_EXTENSIONS:
                        print(f"  {YELLOW}[!] '{target_ext}' does not have a parser yet.{RESET}")
                    else:
                        selected.add(target_ext)
                else:
                    selected.discard(target_ext)
            else:
                print(f"  [!] Number {num} out of range.")

        if confirmed:
            return selected


def rollback_interrupted_job():
    """Deletes vectors created during an interrupted job and removes them from registry."""
    state = load_index_state()
    completed = state.get("completed_files", [])
    if completed:
        delete_chunks_by_file_paths(completed)
        update_indexed_file_registry({}, remove_paths=completed)
        refresh_bm25_index()
    return len(completed)


def run_resumable_indexing(resume: bool = False):
    init_qdrant_collection()
    registry = get_indexed_file_registry()

    if resume:
        state = load_index_state()
        target_path = state["target_path"]
        selected_exts = set(state["selected_extensions"])
        completed_paths = set(state.get("completed_files", []))
        prior_elapsed_sec = float(state.get("elapsed_sec", 0.0))
        ema_bytes_per_sec = float(state.get("ema_bytes_per_sec", 0.0))
        print(f"\n[Resume] Resuming indexing for: {target_path}")
        scan = fast_scan_directory(target_path)
        all_matching_files = [f for f in scan["all_files"] if f["ext"] in selected_exts]
    else:
        prev_locations = load_settings().get("indexed_locations", [])
        print("\n" + "-" * 72)
        if prev_locations:
            print("  PREVIOUSLY INDEXED LOCATIONS IN VECTOR DB:")
            for idx, loc in enumerate(prev_locations, 1):
                print(
                    f"    {idx}. {loc['path']} "
                    f"({loc.get('files_indexed', 0)} files, {loc.get('chunks_indexed', 0)} chunks | {loc.get('last_indexed', '')})"
                )
        else:
            print("  PREVIOUSLY INDEXED LOCATIONS IN VECTOR DB: [None yet]")
        print("-" * 72)

        target_path = input("\nEnter folder or drive path to index (or Enter to cancel): ").strip().strip('"')
        if not target_path:
            return
        if not os.path.exists(target_path):
            print("[Error] Path does not exist.")
            return

        print("\nScanning directory structure and file types...")
        scan = fast_scan_directory(target_path)
        selected_exts = select_file_types_interactive(scan)

        if not selected_exts:
            print("\nNo file types selected. Returning to menu.")
            return

        candidate_files = [f for f in scan["all_files"] if f["ext"] in selected_exts]
        if not candidate_files:
            print("\nNo files matched your selected types.")
            return

        # Check which files are already in Vector DB with identical size & mtime
        already_indexed = []
        new_or_modified = []
        for f in candidate_files:
            rec = registry.get(f["path"])
            if rec and rec.get("size") == f["size"] and rec.get("mtime") == f["mtime"]:
                already_indexed.append(f)
            else:
                new_or_modified.append(f)

        # Remove chunks for files that were deleted from this folder since last index
        current_disk_paths = {f["path"] for f in candidate_files}
        norm_root = os.path.normcase(scan["root_path"])
        deleted_paths = [
            p for p in registry.keys()
            if os.path.normcase(p).startswith(norm_root) and p not in current_disk_paths
        ]
        if deleted_paths:
            delete_chunks_by_file_paths(deleted_paths)
            update_indexed_file_registry({}, remove_paths=deleted_paths)
            refresh_bm25_index()
            print(f"  [Sync] Removed {len(deleted_paths)} deleted file(s) from Vector DB.")

        if already_indexed:
            print("\n" + "=" * 72)
            print(f"  EXISTING VECTOR DB CHECK FOR: {scan['root_path']}")
            print(f"  - Already Indexed (unchanged) : {len(already_indexed)} file(s) ({format_bytes(sum(x['size'] for x in already_indexed))})")
            print(f"  - New or Modified Files       : {len(new_or_modified)} file(s) ({format_bytes(sum(x['size'] for x in new_or_modified))})")
            print("=" * 72)
            print("  1. Index ONLY New & Modified files (Recommended)")
            print("  2. Force Re-Index ALL files in this folder")
            print("  0. Cancel")
            mode_choice = input("\nSelect option (0-2): ").strip()

            if mode_choice == "0":
                return
            elif mode_choice == "2":
                all_matching_files = candidate_files
            else:
                if not new_or_modified:
                    print("\nAll matching files are already up to date in the Vector DB!")
                    return
                all_matching_files = new_or_modified
        else:
            all_matching_files = candidate_files

        completed_paths = set()
        prior_elapsed_sec = 0.0
        ema_bytes_per_sec = 0.0

    total_target_files = len(all_matching_files)
    total_target_bytes = sum(f["size"] for f in all_matching_files)
    target_folders = {f["folder"] for f in all_matching_files}

    if total_target_files == 0:
        print("\nNothing to index.")
        return

    processed_files_count = 0
    empty_skipped = 0
    processed_bytes = 0
    total_chunks_indexed = load_index_state().get("total_chunks", 0) if resume else 0

    for f in all_matching_files:
        if f["path"] in completed_paths:
            processed_files_count += 1
            processed_bytes += f["size"]

    state_obj = {
        "status": "in_progress",
        "pid": os.getpid(),
        "target_path": scan["root_path"],
        "selected_extensions": sorted(list(selected_exts)),
        "total_folders": len(target_folders),
        "total_files": total_target_files,
        "total_bytes": total_target_bytes,
        "processed_files": processed_files_count,
        "processed_bytes": processed_bytes,
        "total_chunks": total_chunks_indexed,
        "elapsed_sec": prior_elapsed_sec,
        "ema_bytes_per_sec": ema_bytes_per_sec,
        "completed_files": list(completed_paths),
        "updated_at": datetime.now().isoformat()
    }
    save_index_state(state_obj)

    start_pct = round((processed_bytes / max(total_target_bytes, 1)) * 100, 1)
    print("\n" + "=" * 72)
    print(f"  INDEXING STARTED | Starting Progress: {start_pct}% ({processed_files_count}/{total_target_files} files)")
    print("  Progress is checkpointed after every file.")
    print("=" * 72 + "\n")

    # Index 1 folder-manifest chunk per directory so folder-content queries work
    if not resume:
        folder_map: Dict[str, List[str]] = {}
        for f in scan["all_files"]:
            if f["ext"] in selected_exts:
                folder_map.setdefault(f["folder"], []).append(f"{f['name']} ({format_bytes(f['size'])})")

        manifest_chunks = []
        for folder_dir, file_list in folder_map.items():
            manifest_text = (
                f"[Folder Overview | Folder: {os.path.basename(folder_dir)} | Path: {folder_dir}]\n"
                f"Total files indexed in this folder: {len(file_list)}.\n"
                f"Files contained in {folder_dir}: {', '.join(file_list)}."
            )
            nlp_data = process_chunk_nlp(manifest_text)
            nlp_data["source_type"] = "file"
            nlp_data["chunk_key"] = f"folder_manifest::{folder_dir}"
            nlp_data["file_name"] = "[Folder Manifest]"
            nlp_data["file_path"] = folder_dir
            nlp_data["folder_path"] = folder_dir
            nlp_data["extension"] = "folder"
            nlp_data["timestamp"] = datetime.now().isoformat()
            manifest_chunks.append(nlp_data)

        if manifest_chunks:
            upsert_conversation_chunks(manifest_chunks)
            total_chunks_indexed += len(manifest_chunks)

    session_start_time = time.perf_counter()
    last_draw_time = 0.0

    def render_progress_line(force: bool = False):
        nonlocal last_draw_time
        now = time.perf_counter()
        if not force and (now - last_draw_time) < 0.35:
            return
        last_draw_time = now

        total_elapsed = prior_elapsed_sec + (now - session_start_time)
        remaining_bytes = max(total_target_bytes - processed_bytes, 0)

        # Smooth ETA: blend 60% EMA speed + 40% overall cumulative speed
        overall_rate = (processed_bytes / total_elapsed) if total_elapsed > 0.2 else 0.0
        if ema_bytes_per_sec > 0 and overall_rate > 0:
            blended_rate = (0.6 * ema_bytes_per_sec) + (0.4 * overall_rate)
        else:
            blended_rate = ema_bytes_per_sec or overall_rate

        eta_sec = (remaining_bytes / blended_rate) if blended_rate > 0 else -1
        eta_str = "00m 00s" if remaining_bytes == 0 else format_duration(eta_sec)

        pct = round(min((processed_bytes / max(total_target_bytes, 1)) * 100, 100.0), 1)
        bar_len = 22
        filled = int(bar_len * pct / 100)
        bar = "#" * filled + "-" * (bar_len - filled)

        line = (
            f"  [{bar}] {pct:>5.1f}% | Files: {processed_files_count}/{total_target_files} "
            f"| {format_bytes(processed_bytes)}/{format_bytes(total_target_bytes)} | ETA: {eta_str}"
        )
        term_width = shutil.get_terminal_size((100, 20)).columns
        padded = line[:term_width - 1].ljust(term_width - 1)
        sys.stdout.write("\r" + padded)
        sys.stdout.flush()

    render_progress_line(force=True)

    for f in all_matching_files:
        if f["path"] in completed_paths:
            continue

        file_t0 = time.perf_counter()
        ext = f["ext"]
        if ext == ".pdf":
            content = read_pdf_file(f["path"])
        else:
            content = read_text_file(f["path"])

        if content.strip():
            chunks = chunk_document_text(content)
            processed_chunks = []
            for idx, chunk_str in enumerate(chunks):
                enriched_text = (
                    f"[File: {f['name']} | Folder: {f['folder']} | Path: {f['path']}]\n"
                    f"{chunk_str}"
                )
                nlp_data = process_chunk_nlp(enriched_text)
                nlp_data["source_type"] = "file"
                nlp_data["chunk_key"] = f"file::{f['path']}::c{idx}"
                nlp_data["file_name"] = f["name"]
                nlp_data["file_path"] = f["path"]
                nlp_data["folder_path"] = f["folder"]
                nlp_data["extension"] = ext
                nlp_data["timestamp"] = datetime.now().isoformat()
                processed_chunks.append(nlp_data)

            upsert_conversation_chunks(processed_chunks)
            total_chunks_indexed += len(processed_chunks)
        else:
            empty_skipped += 1

        file_elapsed = max(time.perf_counter() - file_t0, 0.005)
        file_size_effective = max(f["size"], 512)
        inst_rate = file_size_effective / file_elapsed

        # Update Exponential Moving Average (alpha = 0.25) for stable ETA
        if ema_bytes_per_sec <= 0:
            ema_bytes_per_sec = inst_rate
        else:
            ema_bytes_per_sec = (0.25 * inst_rate) + (0.75 * ema_bytes_per_sec)

        completed_paths.add(f["path"])
        processed_files_count += 1
        processed_bytes += f["size"]

        update_indexed_file_registry({
            f["path"]: {
                "size": f["size"],
                "mtime": f["mtime"],
                "indexed_at": datetime.now().isoformat()
            }
        })

        total_elapsed_now = prior_elapsed_sec + (time.perf_counter() - session_start_time)
        state_obj["processed_files"] = processed_files_count
        state_obj["processed_bytes"] = processed_bytes
        state_obj["total_chunks"] = total_chunks_indexed
        state_obj["elapsed_sec"] = round(total_elapsed_now, 2)
        state_obj["ema_bytes_per_sec"] = round(ema_bytes_per_sec, 2)
        state_obj["completed_files"] = list(completed_paths)
        state_obj["updated_at"] = datetime.now().isoformat()
        save_index_state(state_obj)

        render_progress_line(force=(processed_files_count == total_target_files))

    state_obj["status"] = "completed"
    state_obj["updated_at"] = datetime.now().isoformat()
    save_index_state(state_obj)
    refresh_bm25_index()

    total_db_files = sum(
        1 for p in get_indexed_file_registry()
        if os.path.normcase(p).startswith(os.path.normcase(scan["root_path"]))
    )
    record_indexed_location(
        root_path=scan["root_path"],
        file_count=total_db_files,
        chunk_count=total_chunks_indexed,
        extensions=sorted(list(selected_exts))
    )

    print("\n\n" + "=" * 72)
    print(f"  INDEXING COMPLETE! Indexed {total_chunks_indexed} chunks across {processed_files_count - empty_skipped} file(s).")
    if empty_skipped:
        print(f"  Note: {empty_skipped} file(s) had no extractable text (e.g. empty or scanned image PDFs).")
    print("=" * 72)