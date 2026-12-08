import time
import ollama
from typing import List, Dict, Tuple, Any


def get_installed_models() -> List[str]:
    try:
        response = ollama.list()
        models_list = response.get("models", []) if isinstance(response, dict) else response.models
        names = []
        for m in models_list:
            if isinstance(m, dict):
                names.append(m.get("name", "m"))
            else:
                names.append(getattr(m, "model", getattr(m, "name", str(m))))
        return names
    except Exception as e:
        print(f"[Ollama Error] Could not connect to local Ollama service: {e}")
        return []


def rewrite_query_with_context(model_name: str, cleaned_input: str, chat_history: List[Dict[str, str]]) -> str:
    if not chat_history:
        return cleaned_input

    recent_context = "\n".join(
        f"{t['role'].capitalize()}: {t['content'][:300]}"
        for t in chat_history[-2:]
    )

    rewrite_prompt = f"""Rewrite the Follow-up Input into a single clear standalone search question by replacing pronouns (it, he, she, that) or short words (why, how) using the Recent Context. Output ONLY the rewritten question—no explanation.

Recent Context:
{recent_context}

Follow-up Input: {cleaned_input}
Standalone Question:"""

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": rewrite_prompt}],
            options={"num_predict": 45, "temperature": 0.0, "num_ctx": 1024},
            stream=False,
            keep_alive="10m"
        )
        rewritten = response["message"]["content"].strip().strip('"')
        return rewritten if rewritten else cleaned_input
    except Exception:
        return cleaned_input


def generate_local_response(
    model_name: str,
    resolved_prompt: str,
    chat_history: List[Dict[str, str]],
    long_term_memories: List[str],
    prefix_label: str = ""
) -> Tuple[str, List[Dict[str, Any]], float]:
    """
    Streams LLM tokens live to the CLI and returns:
    (full_response_text, exact_messages_passed_to_llm, time_to_first_token_ms)
    """
    memory_str = "\n---\n".join(long_term_memories) if long_term_memories else "No prior matching conversations found."

    system_prompt = f"""You are a helpful AI Assistant with access to retrieved memories from past conversations AND indexed local computer files/folders.

[RETRIEVED MEMORY & LOCAL FILE CONTEXT]
{memory_str}

Instruction: Use the retrieved context above to answer accurately. If the user asks where a file or folder is located, what is inside a folder, or asks for a summary of a file/folder, cite the exact File name, Folder, and Path shown in the retrieved context."""
    messages = [{"role": "system", "content": system_prompt}]

    for turn in chat_history[-4:]:
        messages.append({"role": turn["role"], "content": turn["content"]})

    messages.append({"role": "user", "content": resolved_prompt})

    full_response = []
    ttft_ms = 0.0
    t_start = time.perf_counter()

    try:
        if prefix_label:
            print(f"\n{prefix_label}", end="", flush=True)

        stream = ollama.chat(
            model=model_name,
            messages=messages,
            stream=True,
            keep_alive="10m"
        )

        first_token = True
        for chunk in stream:
            token = chunk["message"]["content"]
            if first_token and token:
                ttft_ms = round((time.perf_counter() - t_start) * 1000, 2)
                first_token = False
            print(token, end="", flush=True)
            full_response.append(token)

        print("\n")
        return "".join(full_response), messages, ttft_ms

    except Exception as e:
        err_msg = f"[Error generating response from {model_name}]: {e}"
        print(f"\n{err_msg}\n")
        return err_msg, messages, ttft_ms