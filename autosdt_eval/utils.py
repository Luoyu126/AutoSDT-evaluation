import os
import re
import json
import subprocess
import hashlib
import sys
from typing import List, Tuple, Dict, Any, Optional


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_autosdt(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def extract_code_blocks(text: str) -> List[Tuple[str, Optional[str]]]:
    pattern = re.compile(r"```([a-zA-Z0-9_-]+)?\n(.*?)```", re.DOTALL)
    blocks: List[Tuple[str, Optional[str]]] = []
    for m in pattern.finditer(text):
        lang = m.group(1)
        code = m.group(2).strip()
        blocks.append((code, lang.strip() if lang else None))
    return blocks


def normalize_code_fence(text: str) -> str:
    text = re.sub(r"^```[a-zA-Z0-9_-]*\n", "", text)
    text = re.sub(r"\n```$", "", text)
    return text.strip()


def sequence_match_ratio(a: str, b: str) -> float:
    try:
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a, b).ratio()
    except Exception:
        return 0.0


def _safe_run_python(code_path: str, workdir: str, timeout: int = 60):
    try:
        res = subprocess.run(
            [sys.executable, code_path],
            cwd=workdir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            text=True,
        )
        return res.returncode, res.stdout, res.stderr
    except subprocess.TimeoutExpired as e:
        return -2, e.stdout or "", f"TimeoutExpired: {e}"
    except Exception as e:
        return -1, "", f"Exception: {e}"


def file_hash(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except Exception:
        return ""
