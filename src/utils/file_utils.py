"""
src/utils/file_utils.py
───────────────────────
File and path utility functions used across all pipeline modules.

Why centralize these?
    Every pipeline does: check file exists, create dirs, save JSON, load JSON.
    If you write this logic four times across four modules, you get four
    different error messages, four different failure modes, and four places
    to update when the behavior needs to change.
    Centralize once → consistent behavior everywhere.
"""

import os
import json
from typing import Any, Dict


def ensure_dir(path: str) -> str:
    """
    Create directory (and any missing parents) if it doesn't exist.
    Safe to call even if directory already exists.

    Parameters:
        path : Directory path to create.

    Returns:
        The same path (allows chaining: self.output_dir = ensure_dir(...))
    """
    os.makedirs(path, exist_ok=True)
    return path


def assert_file_exists(path: str, label: str = "File") -> None:
    """
    Raise a clear, human-readable FileNotFoundError if path doesn't exist.

    Why not just let Python raise its own error?
        Python's default: "No such file or directory: 'C:\\Users\\...\\thing.mp4'"
        Ours: "Video not found: C:\\Users\\...\\thing.mp4"
        The label makes it immediately obvious what type of file is missing.

    Parameters:
        path  : File path to check.
        label : Human-readable name for the file (e.g. "Video", "Audio file").
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} not found: {path}")


def save_json(data: Dict[str, Any], output_path: str) -> None:
    """
    Save a dictionary as a formatted JSON file.

    Creates parent directory if it doesn't exist.
    Uses UTF-8 encoding — handles non-ASCII characters in transcripts.
    ensure_ascii=False preserves actual Unicode characters (Hindi words, etc.)

    Parameters:
        data        : Dictionary to serialize.
        output_path : Full path to output .json file.
    """
    ensure_dir(os.path.dirname(output_path))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Dict[str, Any]:
    """
    Load a JSON file and return as dictionary.

    Parameters:
        path : Full path to .json file.

    Returns:
        Dictionary with file contents.

    Raises:
        FileNotFoundError : If path does not exist (with clear message).
        json.JSONDecodeError : If file is not valid JSON.
    """
    assert_file_exists(path, "JSON file")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_file_size_kb(path: str) -> float:
    """
    Return file size in kilobytes.

    Parameters:
        path : File path.

    Returns:
        Size in KB as float.
    """
    return os.path.getsize(path) / 1024
