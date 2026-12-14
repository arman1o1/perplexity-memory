"""Tests for perplexity_memory.solver."""

from __future__ import annotations

import math

import pytest

from perplexity_memory.cipher import encrypt, generate_key
from perplexity_memory.language_model import CharacterNGramModel
from perplexity_memory.solver import MCMCDecrypter


@pytest.fixture()
def sample_decrypter() -> MCMCDecrypter:
    lm = CharacterNGramModel(n=2, keep_spaces=True, alpha=0.1)
    lm.train_on_text(
        "the quick brown fox jumps over the lazy dog the quick brown fox jumps over the lazy dog"
    )
    return MCMCDecrypter(lm, seed=123)


def test_key_pinning_and_swap(sample_decrypter: MCMCDecrypter) -> None:
    pinned = {"a": "b", "c": "d"}
    key = sample_decrypter.generate_initial_key("", pinned)

    assert key["a"] == "b"
    assert key["c"] == "d"
    assert len(set(key.values())) == 27

    for _ in range(20):
        new_key = sample_decrypter.propose_swap(key, pinned)
        assert new_key["a"] == "b"
        assert new_key["c"] == "d"
        assert len(set(new_key.values())) == 27


def test_duplicate_plaintext_pin_raises(sample_decrypter: MCMCDecrypter) -> None:
    """Regression test: two ciphertext chars pinned to the same plaintext char must fail."""
    with pytest.raises(ValueError, match="Duplicate plaintext target"):
        sample_decrypter.generate_initial_key("", {"a": "e", "b": "e"})


def test_invalid_chars_in_pin_ignored(sample_decrypter: MCMCDecrypter) -> None:
    pinned = {"!": "a", "a": "1"}
    key = sample_decrypter.generate_initial_key("", pinned)
    assert "!" not in key
    assert "1" not in key.values()
    assert len(set(key.values())) == 27


def test_crack_generator_deterministic_and_improves_score(
    sample_decrypter: MCMCDecrypter,
) -> None:
    plaintext = "the quick brown fox"
    enc_key = generate_key(keep_spaces=True, seed=7)
    ciphertext = encrypt(plaintext, enc_key, keep_spaces=True)

    run1 = list(
        sample_decrypter.crack_generator(
            ciphertext,
            iterations=400,
            initial_temp=0.5,
            cooling_rate=0.99,
            yield_interval=100,
            seed=99,
        )
    )
    run2 = list(
        sample_decrypter.crack_generator(
            ciphertext,
            iterations=400,
            initial_temp=0.5,
            cooling_rate=0.99,
            yield_interval=100,
            seed=99,
        )
    )

    assert len(run1) > 0
    assert run1[-1]["best_key"] == run2[-1]["best_key"]
    assert math.isclose(run1[-1]["best_score"], run2[-1]["best_score"])
    assert run1[-1]["best_score"] >= run1[0]["score"]
    assert math.isfinite(run1[-1]["perplexity"])


def test_crack_with_multiple_restarts(sample_decrypter: MCMCDecrypter) -> None:
    enc_key = generate_key(keep_spaces=True, seed=11)
    ciphertext = encrypt("the quick brown fox jumps over the lazy dog", enc_key, keep_spaces=True)

    result = sample_decrypter.crack(
        ciphertext,
        iterations=300,
        restarts=3,
        seed=42,
    )
    assert len(result.best_key) == 27
    assert len(result.decrypted_text) == len(ciphertext)
    assert math.isfinite(result.best_perplexity)


def test_crack_generator_validates_arguments(sample_decrypter: MCMCDecrypter) -> None:
    with pytest.raises(ValueError, match="iterations"):
        list(sample_decrypter.crack_generator("abc", iterations=0))
    with pytest.raises(ValueError, match="restarts"):
        list(sample_decrypter.crack_generator("abc", restarts=0))
    with pytest.raises(ValueError, match="yield_interval"):
        list(sample_decrypter.crack_generator("abc", yield_interval=0))
    with pytest.raises(ValueError, match="initial_temp"):
        list(sample_decrypter.crack_generator("abc", initial_temp=-1.0))
    with pytest.raises(ValueError, match="initial_temp"):
        list(sample_decrypter.crack_generator("abc", initial_temp=float("nan")))
    with pytest.raises(ValueError, match="cooling_rate"):
        list(sample_decrypter.crack_generator("abc", cooling_rate=0.0))
    with pytest.raises(ValueError, match="cooling_rate"):
        list(sample_decrypter.crack_generator("abc", cooling_rate=1.5))
    with pytest.raises(ValueError, match="cooling_rate"):
        list(sample_decrypter.crack_generator("abc", cooling_rate=float("inf")))
