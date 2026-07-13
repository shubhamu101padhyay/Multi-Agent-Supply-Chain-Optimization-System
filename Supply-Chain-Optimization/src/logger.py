"""
Logging Module
==============
Configures a project-wide logger that writes structured log records to both
the console (stdout) and a rotating file sink under ``logs/``.

Design Goals:
  - One shared logger instance across the entire project (singleton via
    ``logging.getLogger(__name__)`` + module-level setup).
  - Rotating file handler: caps each log file at 5 MB, keeps 5 backups.
  - ISO-8601 timestamps with millisecond precision.
  - Zero external dependencies — only stdlib.
  - Thread-safe (Python's logging module is thread-safe by default).

Usage
-----
Import ``logger`` from this module anywhere in the project:

    >>> from src.logger import logger
    >>> logger.info("Data ingestion started.")
    >>> logger.error("Something went wrong.", exc_info=True)
"""

import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Root directory of the project — one level above ``src/``
_PROJECT_ROOT: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# All log files are stored in ``<project_root>/logs/``
LOG_DIR: str = os.path.join(_PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# One log file per calendar day, e.g.  ``logs/2026_07_13.log``
LOG_FILE_NAME: str = datetime.now().strftime("%Y_%m_%d") + ".log"
LOG_FILE_PATH: str = os.path.join(LOG_DIR, LOG_FILE_NAME)

# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------

_LOG_FORMAT: str = (
    "%(asctime)s.%(msecs)03d | "  # timestamp with milliseconds
    "%(levelname)-8s | "          # padded level name
    "%(name)s | "                 # logger name (module)
    "%(funcName)s:%(lineno)d | "  # function + line
    "%(message)s"
)
_DATE_FORMAT: str = "%Y-%m-%dT%H:%M:%S"

formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

# 1. Rotating file handler — 5 MB per file, up to 5 backups
_file_handler = RotatingFileHandler(
    filename=LOG_FILE_PATH,
    maxBytes=5 * 1024 * 1024,  # 5 MB
    backupCount=5,
    encoding="utf-8",
    delay=False,
)
_file_handler.setFormatter(formatter)
_file_handler.setLevel(logging.DEBUG)

# 2. Console (stdout) handler — INFO and above only
_console_handler = logging.StreamHandler()
_console_handler.setFormatter(formatter)
_console_handler.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Logger Setup
# ---------------------------------------------------------------------------

# Root application logger — ``supply_chain`` namespace
logger: logging.Logger = logging.getLogger("supply_chain")
logger.setLevel(logging.DEBUG)  # capture everything; handlers filter per level

# Avoid duplicate handlers if the module is re-imported (e.g., during tests)
if not logger.handlers:
    logger.addHandler(_file_handler)
    logger.addHandler(_console_handler)

# Prevent propagation to the root logger to avoid duplicate output
logger.propagate = False

# ---------------------------------------------------------------------------
# Module-level startup message
# ---------------------------------------------------------------------------
logger.info("Logger initialised | log file → %s", LOG_FILE_PATH)
