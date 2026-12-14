"""Character-level N-gram language model with Laplace (add-alpha) smoothing."""

from __future__ import annotations

import json
import math
from pathlib import Path

from perplexity_memory.utils import ALPHABET_26, ALPHABET_27, clean_text


class CharacterNGramModel:
    """Character-level N-gram language model with add-alpha smoothing and fast scoring."""

    def __init__(self, n: int = 3, keep_spaces: bool = True, alpha: float = 0.01) -> None:
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be an integer >= 1, got {n!r}.")
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha)
            or alpha <= 0
        ):
            raise ValueError(f"alpha must be a positive finite number, got {alpha!r}.")

        self.n = n
        self.keep_spaces = keep_spaces
        self.alpha = float(alpha)
        self.alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26
        self.vocab_size = len(self.alphabet)

        self.ngram_counts: dict[str, int] = {}
        self.context_counts: dict[str, int] = {}
        self.log_prob_cache: dict[str, float] = {}
        self._unseen_context_log_prob = -math.log(self.vocab_size)
        self._alpha_vocab = self.alpha * self.vocab_size

    def _refresh_derived_constants(self) -> None:
        self.alphabet = ALPHABET_27 if self.keep_spaces else ALPHABET_26
        self.vocab_size = len(self.alphabet)
        self._unseen_context_log_prob = -math.log(self.vocab_size)
        self._alpha_vocab = self.alpha * self.vocab_size
        self.log_prob_cache.clear()

    def train_on_text(self, text: str) -> None:
        """Train the model by counting N-grams and (N-1)-gram contexts in normalized text."""
        cleaned = clean_text(text, self.keep_spaces)

        self.ngram_counts.clear()
        self.context_counts.clear()
        self.log_prob_cache.clear()

        n = self.n
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts
        for i in range(len(cleaned) - n + 1):
            ngram = cleaned[i : i + n]
            context = ngram[:-1]
            ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
            context_counts[context] = context_counts.get(context, 0) + 1

    def get_ngram_log_prob(self, ngram: str) -> float:
        """Return ``log P(c | context)`` using add-alpha smoothing."""
        if len(ngram) != self.n:
            raise ValueError(f"N-gram must have length {self.n}, got {len(ngram)}.")

        cached = self.log_prob_cache.get(ngram)
        if cached is not None:
            return cached

        context = ngram[:-1]
        context_count = self.context_counts.get(context, 0)
        if context_count == 0:
            log_prob = self._unseen_context_log_prob
        else:
            ngram_count = self.ngram_counts.get(ngram, 0)
            prob = (ngram_count + self.alpha) / (context_count + self._alpha_vocab)
            log_prob = math.log(prob)

        self.log_prob_cache[ngram] = log_prob
        return log_prob

    def score_text(self, text: str) -> float:
        """Fast hot-loop log-likelihood computation on already-normalized/cipher-aligned text."""
        n = self.n
        length = len(text)
        if length < n:
            return 0.0

        cache = self.log_prob_cache
        ngram_counts = self.ngram_counts
        context_counts = self.context_counts
        alpha = self.alpha
        alpha_vocab = self._alpha_vocab
        unseen_lp = self._unseen_context_log_prob
        log = math.log

        total = 0.0
        for i in range(length - n + 1):
            ngram = text[i : i + n]
            lp = cache.get(ngram)
            if lp is None:
                context_count = context_counts.get(ngram[:-1], 0)
                if context_count == 0:
                    lp = unseen_lp
                else:
                    lp = log((ngram_counts.get(ngram, 0) + alpha) / (context_count + alpha_vocab))
                cache[ngram] = lp
            total += lp

        return total

    def get_log_likelihood(self, text: str, *, clean: bool = True) -> float:
        """Compute total log-likelihood of ``text`` (normalizing first when ``clean=True``)."""
        target = clean_text(text, self.keep_spaces) if clean else text
        return self.score_text(target)

    def perplexity(self, text: str, *, clean: bool = True) -> float:
        """Compute character-level perplexity ``exp(-LL / num_ngrams)``."""
        target = clean_text(text, self.keep_spaces) if clean else text
        num_ngrams = len(target) - self.n + 1
        if num_ngrams <= 0:
            return float("inf")
        ll = self.score_text(target)
        return math.exp(-ll / num_ngrams)

    def save(self, filepath: str | Path) -> None:
        """Save the model state to a JSON file."""
        data = {
            "n": self.n,
            "keep_spaces": self.keep_spaces,
            "alpha": self.alpha,
            "ngram_counts": self.ngram_counts,
            "context_counts": self.context_counts,
        }
        Path(filepath).write_text(json.dumps(data), encoding="utf-8")

    def load(self, filepath: str | Path) -> None:
        """Load the model state from a JSON file."""
        data = json.loads(Path(filepath).read_text(encoding="utf-8"))
        raw_n = data["n"]
        if isinstance(raw_n, bool) or not isinstance(raw_n, int) or raw_n < 1:
            raise ValueError(f"Loaded model has invalid n={raw_n!r}; must be an integer >= 1.")
        raw_alpha = data["alpha"]
        if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
            raise ValueError(
                f"Loaded model has invalid alpha={raw_alpha!r}; must be a positive finite number."
            )
        alpha = float(raw_alpha)
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(
                f"Loaded model has invalid alpha={alpha!r}; must be a positive finite number."
            )
        n = raw_n

        self.n = n
        self.keep_spaces = bool(data["keep_spaces"])
        self.alpha = alpha
        self.ngram_counts = {str(k): int(v) for k, v in data["ngram_counts"].items()}
        self.context_counts = {str(k): int(v) for k, v in data["context_counts"].items()}
        self._refresh_derived_constants()

    @classmethod
    def from_file(cls, filepath: str | Path) -> CharacterNGramModel:
        """Instantiate and load a ``CharacterNGramModel`` from a JSON file."""
        model = cls()
        model.load(filepath)
        return model
