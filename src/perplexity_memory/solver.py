"""MCMC and Simulated Annealing substitution cipher solver."""

from __future__ import annotations

import math
import random
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from typing import TypedDict

from perplexity_memory.cipher import decrypt, make_translation_table
from perplexity_memory.language_model import CharacterNGramModel
from perplexity_memory.utils import ALPHABET_26, ALPHABET_27


class CrackUpdate(TypedDict):
    """Progress snapshot yielded during MCMC Simulated Annealing."""

    step: int
    restart: int
    temp: float
    score: float
    best_score: float
    perplexity: float
    decrypted: str
    current_decrypted: str
    best_key: dict[str, str]
    current_key: dict[str, str]


@dataclass(frozen=True, slots=True)
class CrackResult:
    """Final outcome returned by ``MCMCDecrypter.crack``."""

    best_key: dict[str, str]
    best_score: float
    best_perplexity: float
    decrypted_text: str


class MCMCDecrypter:
    """Markov Chain Monte Carlo / Simulated Annealing decrypter."""

    def __init__(self, language_model: CharacterNGramModel, *, seed: int | None = None) -> None:
        self.lm = language_model
        self.keep_spaces = language_model.keep_spaces
        self.alphabet = ALPHABET_27 if self.keep_spaces else ALPHABET_26
        self._alphabet_set = frozenset(self.alphabet)
        self._seed = seed

    def _clean_and_validate_pins(self, pinned_mappings: Mapping[str, str] | None) -> dict[str, str]:
        """Filter pins to the active alphabet and enforce bijection (no duplicate targets)."""
        if not pinned_mappings:
            return {}
        cleaned: dict[str, str] = {}
        seen_plains: dict[str, str] = {}
        for cipher_char, plain_char in pinned_mappings.items():
            if cipher_char not in self._alphabet_set or plain_char not in self._alphabet_set:
                continue
            if plain_char in seen_plains and seen_plains[plain_char] != cipher_char:
                raise ValueError(
                    f"Duplicate plaintext target {plain_char!r} in pinned mappings "
                    f"({seen_plains[plain_char]!r} and {cipher_char!r}). "
                    "Pinned mappings must be bijective."
                )
            cleaned[cipher_char] = plain_char
            seen_plains[plain_char] = cipher_char
        return cleaned

    def generate_initial_key(
        self,
        ciphertext: str = "",
        pinned_mappings: Mapping[str, str] | None = None,
        *,
        rng: random.Random | None = None,
    ) -> dict[str, str]:
        """Generate an initial bijective decryption key respecting ``pinned_mappings``."""
        del ciphertext  # Kept in signature for backwards compatibility.
        pins = self._clean_and_validate_pins(pinned_mappings)
        generator = rng if rng is not None else random.Random(self._seed)

        pinned_plains = set(pins.values())
        available_plains = [p for p in self.alphabet if p not in pinned_plains]
        generator.shuffle(available_plains)

        decryption_key = dict(pins)
        plain_idx = 0
        for c in sorted(self.alphabet):
            if c not in decryption_key:
                decryption_key[c] = available_plains[plain_idx]
                plain_idx += 1

        return decryption_key

    def propose_swap(
        self,
        key: Mapping[str, str],
        pinned_mappings: Mapping[str, str] | None = None,
        *,
        rng: random.Random | None = None,
    ) -> dict[str, str]:
        """Propose a new key by swapping the plaintext values of two unpinned cipher symbols."""
        pins = self._clean_and_validate_pins(pinned_mappings)
        swappable = [c for c in key if c not in pins]
        if len(swappable) < 2:
            return dict(key)

        generator = rng if rng is not None else random.Random(self._seed)
        c1, c2 = generator.sample(swappable, 2)
        new_key = dict(key)
        new_key[c1], new_key[c2] = new_key[c2], new_key[c1]
        return new_key

    def crack_generator(
        self,
        ciphertext: str,
        iterations: int = 10000,
        initial_temp: float = 1.0,
        cooling_rate: float = 0.9995,
        pinned_mappings: Mapping[str, str] | None = None,
        yield_interval: int = 100,
        *,
        restarts: int = 1,
        seed: int | None = None,
    ) -> Generator[CrackUpdate, None, tuple[dict[str, str], float]]:
        """Run MCMC Simulated Annealing and yield periodic progress snapshots."""
        if iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {iterations!r}.")
        if restarts < 1:
            raise ValueError(f"restarts must be >= 1, got {restarts!r}.")
        if yield_interval < 1:
            raise ValueError(f"yield_interval must be >= 1, got {yield_interval!r}.")
        if not math.isfinite(initial_temp) or initial_temp < 0:
            raise ValueError(f"initial_temp must be a finite number >= 0, got {initial_temp!r}.")
        if not math.isfinite(cooling_rate) or cooling_rate <= 0 or cooling_rate > 1.0:
            raise ValueError(f"cooling_rate must be in (0, 1], got {cooling_rate!r}.")

        pins = self._clean_and_validate_pins(pinned_mappings)
        effective_seed = self._seed if seed is None else seed
        rng = random.Random(effective_seed)
        score_text = self.lm.score_text
        num_ngrams = max(0, len(ciphertext) - self.lm.n + 1)

        swappable = [c for c in sorted(self.alphabet) if c not in pins]
        n_swappable = len(swappable)
        swappable_ords = [ord(c) for c in swappable]

        global_best_key: dict[str, str] = {}
        global_best_score = float("-inf")
        total_steps = iterations * restarts
        global_step = 0

        for restart_idx in range(1, restarts + 1):
            current_key = self.generate_initial_key(ciphertext, pins, rng=rng)
            trans_table = make_translation_table(current_key)
            current_score = score_text(ciphertext.translate(trans_table))

            if current_score > global_best_score:
                global_best_score = current_score
                global_best_key = dict(current_key)

            temp = initial_temp
            rand_range = rng.randrange
            rand_float = rng.random
            exp = math.exp

            for step in range(1, iterations + 1):
                global_step += 1

                if n_swappable >= 2:
                    i1 = rand_range(n_swappable)
                    i2 = rand_range(n_swappable - 1)
                    if i2 >= i1:
                        i2 += 1
                    c1, c2 = swappable[i1], swappable[i2]
                    o1, o2 = swappable_ords[i1], swappable_ords[i2]

                    # Swap in-place on translation table for zero-allocation proposal
                    v1, v2 = trans_table[o1], trans_table[o2]
                    trans_table[o1], trans_table[o2] = v2, v1
                    proposed_score = score_text(ciphertext.translate(trans_table))

                    delta = proposed_score - current_score
                    if delta > 0.0:
                        accept = True
                    elif temp > 0.0:
                        ratio = delta / temp
                        accept = ratio > -700.0 and rand_float() < exp(ratio)
                    else:
                        accept = False

                    if accept:
                        current_key[c1], current_key[c2] = v2, v1
                        current_score = proposed_score
                        if current_score > global_best_score:
                            global_best_score = current_score
                            global_best_key = dict(current_key)
                    else:
                        # Revert swap in-place
                        trans_table[o1], trans_table[o2] = v1, v2

                temp *= cooling_rate

                if (
                    global_step == 1
                    or step % yield_interval == 0
                    or step == iterations
                    or global_step == total_steps
                ):
                    ppl = (
                        math.exp(-global_best_score / num_ngrams)
                        if num_ngrams > 0
                        else float("inf")
                    )
                    yield CrackUpdate(
                        step=global_step,
                        restart=restart_idx,
                        temp=temp,
                        score=current_score,
                        best_score=global_best_score,
                        perplexity=ppl,
                        decrypted=decrypt(ciphertext, global_best_key),
                        current_decrypted=ciphertext.translate(trans_table),
                        best_key=dict(global_best_key),
                        current_key=dict(current_key),
                    )

        return global_best_key, global_best_score

    def crack(
        self,
        ciphertext: str,
        iterations: int = 10000,
        initial_temp: float = 1.0,
        cooling_rate: float = 0.9995,
        pinned_mappings: Mapping[str, str] | None = None,
        *,
        restarts: int = 1,
        seed: int | None = None,
    ) -> CrackResult:
        """Run MCMC Simulated Annealing to completion and return the best ``CrackResult``."""
        gen = self.crack_generator(
            ciphertext,
            iterations=iterations,
            initial_temp=initial_temp,
            cooling_rate=cooling_rate,
            pinned_mappings=pinned_mappings,
            yield_interval=iterations,
            restarts=restarts,
            seed=seed,
        )
        last_update: CrackUpdate | None = None
        for update in gen:
            last_update = update
        if last_update is None:
            raise RuntimeError("crack_generator produced no updates.")
        return CrackResult(
            best_key=last_update["best_key"],
            best_score=last_update["best_score"],
            best_perplexity=last_update["perplexity"],
            decrypted_text=last_update["decrypted"],
        )
