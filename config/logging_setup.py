"""Shared logging configuration.

Every entry point calls :func:`setup_logging` once at startup; every module then
just does ``logger = logging.getLogger(__name__)``.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path

from config.settings import LOGS_DIR

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_configured = False


def configure_console_encoding() -> None:
    """Force stdout/stderr to UTF-8.

    Windows consoles default to cp1252, which cannot encode the rupee sign or the
    emoji in our reports and raises ``UnicodeEncodeError`` mid-print. Reconfigure
    the streams rather than restricting what the reports are allowed to say.

    Safe to call repeatedly, and a no-op on streams that can't be reconfigured
    (pytest capture, redirected pipes).
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass


def setup_logging(level: int = logging.INFO, log_file: str = "bot.log") -> None:
    """Configure root logging to both stderr and a rotating file.

    Safe to call more than once; only the first call takes effect.

    Args:
        level: Minimum level to emit.
        log_file: File name inside the logs/ directory.
    """
    global _configured
    if _configured:
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    configure_console_encoding()

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(formatter)

    file_handler = logging.handlers.RotatingFileHandler(
        LOGS_DIR / log_file, maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(console)
    root.addHandler(file_handler)

    # These libraries are chatty at INFO and drown out our own logs.
    for noisy in ("urllib3", "httpx", "matplotlib", "yfinance", "peewee"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_log_path(log_file: str = "bot.log") -> Path:
    """Return the absolute path of a log file inside the logs/ directory."""
    return LOGS_DIR / log_file
