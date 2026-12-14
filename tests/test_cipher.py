"""Tests for perplexity_memory.utils and perplexity_memory.cipher."""

from __future__ import annotations

import pytest

from perplexity_memory.cipher import decrypt, encrypt, generate_key, get_decryption_key
from perplexity_memory.utils import ALPHABET_26, ALPHABET_27, clean_text, sanitize_ciphertext


def test_clean_text() -> None:
    text = "Hello, World! 123 @#$"
    assert clean_text(text, keep_spaces=True) == "hello world"
    assert clean_text(text, keep_spaces=False) == "helloworld"


def test_sanitize_ciphertext_preserves_encrypted_spaces() -> None:
    """Regression test: repeated and leading/trailing encrypted spaces must stay intact."""
    raw = "  s  eth eb  \n"
    assert sanitize_ciphertext(raw, keep_spaces=True) == "  s  eth eb  "
    assert sanitize_ciphertext(raw, keep_spaces=False) == "setheb"


def test_key_generation_and_seeding() -> None:
    key27 = generate_key(keep_spaces=True, seed=42)
    assert len(key27) == 27
    assert set(key27.keys()) == set(ALPHABET_27)
    assert set(key27.values()) == set(ALPHABET_27)
    assert key27 == generate_key(keep_spaces=True, seed=42)

    key26 = generate_key(keep_spaces=False, seed=42)
    assert len(key26) == 26
    assert set(key26.keys()) == set(ALPHABET_26)
    assert set(key26.values()) == set(ALPHABET_26)


def test_get_decryption_key_rejects_non_bijective() -> None:
    with pytest.raises(ValueError, match="not bijective"):
        get_decryption_key({"a": "x", "b": "x"})


def test_encrypt_decrypt_roundtrip_including_encrypted_spaces() -> None:
    plaintext = "see the bee"
    key = {c: c for c in ALPHABET_27}
    key["e"], key[" "] = " ", "e"
    dec_key = get_decryption_key(key)

    ciphertext = encrypt(plaintext, key, keep_spaces=True)
    assert ciphertext == "s  eth eb  "
    sanitized = sanitize_ciphertext(ciphertext + "\n", keep_spaces=True)
    assert decrypt(sanitized, dec_key) == plaintext
