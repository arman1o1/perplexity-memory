"""Monoalphabetic substitution cipher operations."""

from __future__ import annotations

import random
from collections.abc import Mapping

from perplexity_memory.utils import ALPHABET_26, ALPHABET_27, clean_text


def generate_key(keep_spaces: bool = True, *, seed: int | None = None) -> dict[str, str]:
    """Generate a random bijective substitution key over the 26- or 27-char alphabet."""
    alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26
    rng = random.Random(seed) if seed is not None else random
    shuffled = list(alphabet)
    rng.shuffle(shuffled)
    return dict(zip(alphabet, shuffled, strict=True))


def get_decryption_key(encryption_key: Mapping[str, str]) -> dict[str, str]:
    """Invert a bijective encryption key mapping into a decryption key."""
    inverted: dict[str, str] = {}
    for plain_char, cipher_char in encryption_key.items():
        if cipher_char in inverted:
            raise ValueError(
                f"Encryption key is not bijective: duplicate ciphertext symbol {cipher_char!r}."
            )
        inverted[cipher_char] = plain_char
    return inverted


def make_translation_table(key: Mapping[str, str]) -> dict[int, str]:
    """Build a ``str.translate`` table from a single-character substitution mapping."""
    return {ord(src): dst for src, dst in key.items() if len(src) == 1}


def encrypt(text: str, key: Mapping[str, str], keep_spaces: bool = True) -> str:
    """Normalize plaintext and encrypt it using ``key``."""
    cleaned = clean_text(text, keep_spaces=keep_spaces)
    return cleaned.translate(make_translation_table(key))


def decrypt(text: str, decryption_key: Mapping[str, str]) -> str:
    """Decrypt ``text`` using ``decryption_key`` (unmapped characters stay unchanged)."""
    return text.translate(make_translation_table(decryption_key))
