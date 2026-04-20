"""
src/utils/logger.py
───────────────────
Centralized logging for all pipeline modules.

Why not print()?
    print() has no timestamp, no severity level, no file output.
    When running via FastAPI or background process, print() disappears.
    A proper logger:
        - Timestamps every event
        - Classifies by severity (INFO, WARNING, ERROR, DEBUG)
        - Writes to both console AND a log file simultaneously
        - Lets you replay exactly what happened and when

Usage:
    from src.utils.logger import get_logger
    logger = get_logger("AudioPipeline", log_dir="logs/")
    logger.info("Extraction started")
    logger.warning("Low energy audio — check microphone")
    logger.error("FFmpeg not found in PATH")
"""

import logging
import os
from datetime import datetime


def get_logger(name: str, log_dir: str = None) -> logging.Logger:
    """
    Returns a named logger with console + optional file output.

    Parameters:
        name    : Module name — appears in every log line for traceability.
                  Use the class/module name. e.g. "AudioPipeline", "NLPPipeline"
        log_dir : If provided, also writes logs to a timestamped .log file here.
                  If None, logs only to console.

    Returns:
        Configured logging.Logger instance.

    Notes:
        Calling get_logger("AudioPipeline") twice returns the same logger object.
        Python's logging module is a singleton per name — handlers are not duplicated.
    """
    logger = logging.getLogger(name)

    # Guard: if this logger was already configured, return it as-is.
    # Without this, each import would add another handler → duplicate log lines.
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)  # Capture everything; handlers filter by level

    # ── Formatter ─────────────────────────────────────────────────────────────
    # Format: [2025-07-15 14:32:01] INFO     | AudioPipeline | Message here
    formatter = logging.Formatter(
        fmt="[%(asctime)s] %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── Console Handler ────────────────────────────────────────────────────────
    # Shows INFO and above in terminal.
    # DEBUG messages are suppressed here (too verbose for normal runs).
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ── File Handler (optional) ────────────────────────────────────────────────
    # Writes DEBUG and above to file.
    # Captures everything — useful for diagnosing subtle issues post-run.
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file  = os.path.join(log_dir, f"{name}_{timestamp}.log")

        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # Log the log file location itself — so you know where to look
        logger.debug(f"Log file: {log_file}")

    return logger
