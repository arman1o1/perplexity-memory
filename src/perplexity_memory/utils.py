"""Alphabet constants and text normalization helpers."""

from __future__ import annotations

import re

ALPHABET_26 = "abcdefghijklmnopqrstuvwxyz"
ALPHABET_27 = ALPHABET_26 + " "

_NON_ALPHA_SPACE_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_NON_ALPHA_RE = re.compile(r"[^a-z]")
_NON_CIPHER_27_RE = re.compile(r"[^a-z ]")


def clean_text(text: str, keep_spaces: bool = True) -> str:
    """Normalize raw corpus/plaintext to lowercase a-z (and collapsed single spaces)."""
    lowered = text.lower()
    if keep_spaces:
        cleaned = _NON_ALPHA_SPACE_RE.sub(" ", lowered)
        return _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return _NON_ALPHA_RE.sub("", lowered)


def sanitize_ciphertext(text: str, keep_spaces: bool = True) -> str:
    """Normalize ciphertext without collapsing or stripping encrypted space characters.

    When spaces are part of the cipher alphabet (27-symbol mode), repeated or
    leading/trailing spaces may represent real encrypted letters (e.g. ``'ee' -> '  '``).
    Only characters outside the active alphabet (such as newlines) are removed.
    """
    lowered = text.lower()
    if keep_spaces:
        return _NON_CIPHER_27_RE.sub("", lowered)
    return _NON_ALPHA_RE.sub("", lowered)
