"""
Custom Exception Handling Module
=================================
Provides a rich, traceback-aware custom exception class for the
Multi-Agent Supply Chain Optimization System.

Design Goals:
  - Capture precise file name, line number, and error message from the
    Python traceback at the point of raise.
  - Wrap *any* underlying exception while preserving the original cause
    via exception chaining (__cause__).
  - Zero external dependencies — only stdlib modules.
"""

import sys
import traceback
from typing import Optional


# ---------------------------------------------------------------------------
# Helper: build a human-readable error detail string
# ---------------------------------------------------------------------------

def _get_error_detail(error: Exception, error_detail: sys) -> str:  # type: ignore[valid-type]
    """
    Extract structured information from the active exception traceback.

    Parameters
    ----------
    error : Exception
        The caught exception instance.
    error_detail : sys module
        Pass ``sys`` here so the function can call ``sys.exc_info()``.

    Returns
    -------
    str
        A formatted string: "[FileName] | Line [N] | [ErrorType]: [Message]"
    """
    # exc_info() returns (type, value, traceback_object)
    _, _, exc_tb = error_detail.exc_info()

    if exc_tb is not None:
        # Walk to the last (innermost) frame — where the error actually occurred
        tb_frames = traceback.extract_tb(exc_tb)
        last_frame = tb_frames[-1] if tb_frames else None
        file_name = last_frame.filename if last_frame else "<unknown>"
        line_number = last_frame.lineno if last_frame else -1
    else:
        file_name = "<unknown>"
        line_number = -1

    error_message = (
        f"[File] {file_name} "
        f"| [Line] {line_number} "
        f"| [{type(error).__name__}]: {str(error)}"
    )
    return error_message


# ---------------------------------------------------------------------------
# Custom Exception Class
# ---------------------------------------------------------------------------

class SupplyChainException(Exception):
    """
    Project-wide custom exception for the Supply Chain Optimization System.

    Usage
    -----
    Wrap any caught exception inside an ``except`` block:

    >>> try:
    ...     risky_operation()
    ... except Exception as e:
    ...     raise SupplyChainException(e, sys) from e

    Attributes
    ----------
    error_message : str
        Human-readable string capturing file, line, and original error.
    original_error : Exception
        The unwrapped original exception for programmatic inspection.
    """

    def __init__(self, error: Exception, error_detail: sys, context: Optional[str] = None):  # type: ignore[valid-type]
        """
        Parameters
        ----------
        error : Exception
            The original caught exception.
        error_detail : sys module
            Pass the ``sys`` module so traceback info can be extracted.
        context : str, optional
            An optional human-readable label (e.g., component or stage name)
            that is prepended to the error message for faster triage.
        """
        super().__init__(str(error))

        self.original_error: Exception = error
        self.context: Optional[str] = context

        raw_detail = _get_error_detail(error, error_detail)

        if context:
            self.error_message: str = f"[Context: {context}] >> {raw_detail}"
        else:
            self.error_message = raw_detail

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        """Return the detailed error message when the exception is printed."""
        return self.error_message

    def __repr__(self) -> str:
        return (
            f"SupplyChainException("
            f"context={self.context!r}, "
            f"message={self.error_message!r})"
        )
