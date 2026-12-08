import os
import json
import ctypes
from typing import Dict, Any

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SETTINGS_PATH = os.path.join(DATA_DIR, "app_settings.json")
INDEX_STATE_PATH = os.path.join(DATA_DIR, "index_state.json")

DEFAULT_SETTINGS = {
    "active_model": None,
    "debug_mode": False,
    "last_target_path": "",
    "indexed_locations": [],
    "indexed_file_registry": {}
}


def _ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)


def load_settings() -> Dict[str, Any]:
    _ensure_data_dir()
    if not os.path.exists(SETTINGS_PATH):
        save_settings(DEFAULT_SETTINGS)
        return dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        merged = dict(DEFAULT_SETTINGS)
        merged.update(data)
        return merged
    except Exception:
        return dict(DEFAULT_SETTINGS)


def save_settings(settings: Dict[str, Any]):
    _ensure_data_dir()
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)


def load_index_state() -> Dict[str, Any]:
    _ensure_data_dir()
    if not os.path.exists(INDEX_STATE_PATH):
        return {"status": "idle"}
    try:
        with open(INDEX_STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"status": "idle"}


def save_index_state(state: Dict[str, Any]):
    _ensure_data_dir()
    tmp_path = INDEX_STATE_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp_path, INDEX_STATE_PATH)


def clear_index_state():
    save_index_state({"status": "idle"})


def is_pid_running(pid: int) -> bool:
    """Checks if a process ID is currently alive on Windows or POSIX."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if handle:
            exit_code = ctypes.c_ulong()
            ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            ctypes.windll.kernel32.CloseHandle(handle)
            return exit_code.value == 259  # STILL_ACTIVE
        return False
    else:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def check_indexing_lock() -> Dict[str, Any]:
    """
    Returns indexing lock status:
    - mode == 'none': safe to chat
    - mode == 'active_other_terminal': another terminal is currently indexing
    - mode == 'interrupted': previous indexing stopped mid-way and must resume/complete
    """
    state = load_index_state()
    if state.get("status") != "in_progress":
        return {"mode": "none", "state": state}

    total_bytes = max(state.get("total_bytes", 1), 1)
    done_bytes = state.get("processed_bytes", 0)
    pct = round(min((done_bytes / total_bytes) * 100, 99.9), 1)
    state["percent"] = pct

    owner_pid = state.get("pid", -1)
    if owner_pid != os.getpid() and is_pid_running(owner_pid):
        return {"mode": "active_other_terminal", "state": state}

    return {"mode": "interrupted", "state": state}


def record_indexed_location(root_path: str, file_count: int, chunk_count: int, extensions: list):
    """Saves or updates a previously indexed folder path in app_settings.json."""
    from datetime import datetime
    settings = load_settings()
    locations = settings.get("indexed_locations", [])

    norm_target = os.path.normcase(os.path.abspath(root_path))
    updated = False
    for loc in locations:
        if os.path.normcase(os.path.abspath(loc.get("path", ""))) == norm_target:
            loc["files_indexed"] = file_count
            loc["chunks_indexed"] = chunk_count
            loc["extensions"] = extensions
            loc["last_indexed"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            updated = True
            break

    if not updated:
        locations.append({
            "path": os.path.abspath(root_path),
            "files_indexed": file_count,
            "chunks_indexed": chunk_count,
            "extensions": extensions,
            "last_indexed": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

    settings["indexed_locations"] = locations
    settings["last_target_path"] = os.path.abspath(root_path)
    save_settings(settings)

def get_indexed_file_registry() -> Dict[str, Dict[str, Any]]:
    return load_settings().get("indexed_file_registry", {})


def update_indexed_file_registry(updates: Dict[str, Dict[str, Any]], remove_paths: list = None):
    settings = load_settings()
    registry = settings.get("indexed_file_registry", {})
    registry.update(updates)
    if remove_paths:
        for p in remove_paths:
            registry.pop(p, None)
    settings["indexed_file_registry"] = registry
    save_settings(settings)