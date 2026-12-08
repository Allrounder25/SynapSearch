import os
import logging
from typing import List, Dict, Any
from pypdf import PdfReader

logging.getLogger("pypdf").setLevel(logging.ERROR)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".py", ".json", ".csv"}

def read_text_file(file_path: str) -> str:
    """Reads standard text-based files."""
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"[FileLoader] Error reading {file_path}: {e}")
        return ""

def read_pdf_file(file_path: str) -> str:
    """Extracts text content from PDF documents."""
    text = ""
    try:
        reader = PdfReader(file_path)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    except Exception as e:
        print(f"[FileLoader] Error reading PDF {file_path}: {e}")
    return text

def load_documents_from_directory(folder_path: str) -> List[Dict[str, Any]]:
    """
    Recursively crawls a folder path and extracts text + file metadata.
    """
    documents = []
    
    if not os.path.exists(folder_path):
        print(f"[FileLoader] Warning: Path '{folder_path}' does not exist.")
        return documents

    for root, _, files in os.walk(folder_path):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                full_path = os.path.join(root, file)
                
                if ext == ".pdf":
                    content = read_pdf_file(full_path)
                else:
                    content = read_text_file(full_path)
                
                if content.strip():
                    documents.append({
                        "file_name": file,
                        "file_path": full_path,
                        "extension": ext,
                        "content": content
                    })
                    print(f"[FileLoader] Loaded: {file} ({len(content)} chars)")

    print(f"[FileLoader] Total loaded documents: {len(documents)}")
    return documents