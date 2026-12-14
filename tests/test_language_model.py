"""Tests for perplexity_memory.language_model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from perplexity_memory.language_model import CharacterNGramModel


@pytest.mark.parametrize("bad_n", [0, -1, True])
def test_invalid_n_raises(bad_n: Any) -> None:
    with pytest.raises(ValueError, match="n must be"):
        CharacterNGramModel(n=bad_n)


@pytest.mark.parametrize("bad_alpha", [0.0, -0.5, False, float("nan"), float("inf")])
def test_invalid_alpha_raises(bad_alpha: Any) -> None:
    with pytest.raises(ValueError, match="alpha must be"):
        CharacterNGramModel(alpha=bad_alpha)


def test_training_and_counts() -> None:
    model = CharacterNGramModel(n=3, keep_spaces=False, alpha=0.1)
    model.train_on_text("abcabc")

    assert model.ngram_counts.get("abc", 0) == 2
    assert model.ngram_counts.get("bca", 0) == 1
    assert model.context_counts.get("ab", 0) == 2
    assert model.context_counts.get("bc", 0) == 1


def test_log_likelihood_perplexity_and_validation() -> None:
    model = CharacterNGramModel(n=2, keep_spaces=False, alpha=1.0)
    model.train_on_text("abcabc")

    expected_log_prob = math.log(3 / 28)
    assert math.isclose(model.get_ngram_log_prob("ab"), expected_log_prob)
    assert math.isclose(model.get_log_likelihood("ab"), expected_log_prob)
    assert math.isclose(model.score_text("ab"), expected_log_prob)
    assert math.isclose(model.perplexity("ab"), math.exp(-expected_log_prob))
    assert math.isinf(model.perplexity("a"))

    with pytest.raises(ValueError, match="length 2"):
        model.get_ngram_log_prob("abc")


def test_score_text_matches_get_log_likelihood_without_space_mangling() -> None:
    model = CharacterNGramModel(n=2, keep_spaces=True, alpha=0.1)
    model.train_on_text("the quick brown fox")

    # Repeated spaces should be scored as actual 2-grams when clean=False / score_text
    raw = "a  b"
    ll_no_clean = model.get_log_likelihood(raw, clean=False)
    ll_score = model.score_text(raw)
    assert math.isclose(ll_no_clean, ll_score)
    expected = (
        model.get_ngram_log_prob("a ")
        + model.get_ngram_log_prob("  ")
        + model.get_ngram_log_prob(" b")
    )
    assert math.isclose(ll_score, expected)


def test_save_and_from_file_roundtrip(tmp_path: Path) -> None:
    model = CharacterNGramModel(n=3, keep_spaces=True, alpha=0.01)
    model.train_on_text("sample text for language modeling")

    filepath = tmp_path / "model.json"
    model.save(filepath)

    loaded = CharacterNGramModel.from_file(filepath)
    assert loaded.n == model.n
    assert loaded.keep_spaces == model.keep_spaces
    assert loaded.alpha == model.alpha
    assert loaded.ngram_counts == model.ngram_counts
    assert loaded.context_counts == model.context_counts
    assert math.isclose(
        loaded.get_log_likelihood("sample text"),
        model.get_log_likelihood("sample text"),
    )


@pytest.mark.parametrize(
    ("bad_n", "bad_alpha"),
    [
        (0, 0.01),
        (True, 0.01),
        (3, float("nan")),
        (3, 0.0),
    ],
)
def test_load_rejects_invalid_hyperparameters(tmp_path: Path, bad_n: Any, bad_alpha: Any) -> None:
    filepath = tmp_path / "bad_model.json"
    filepath.write_text(
        json.dumps(
            {
                "n": bad_n,
                "keep_spaces": True,
                "alpha": bad_alpha,
                "ngram_counts": {},
                "context_counts": {},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Loaded model has invalid"):
        CharacterNGramModel.from_file(filepath)
