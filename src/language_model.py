import json
import math
from typing import Dict
from src.utils import ALPHABET_26, ALPHABET_27, clean_text

class CharacterNGramModel:
    def __init__(self, n: int = 3, keep_spaces: bool = True, alpha: float = 0.01):
        self.n = n
        self.keep_spaces = keep_spaces
        self.alpha = alpha
        self.alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26
        self.vocab_size = len(self.alphabet)
        
        # Count tables
        self.ngram_counts: Dict[str, int] = {}
        self.context_counts: Dict[str, int] = {}
        self.log_prob_cache: Dict[str, float] = {}

    def train_on_text(self, text: str):
        """
        Trains the model by counting N-grams and (N-1)-gram contexts in the normalized text.
        """
        cleaned = clean_text(text, self.keep_spaces)
        
        # Reset counts
        self.ngram_counts.clear()
        self.context_counts.clear()
        self.log_prob_cache.clear()
        
        n = self.n
        # Slide a window of size n and n-1
        for i in range(len(cleaned) - n + 1):
            ngram = cleaned[i:i+n]
            context = ngram[:-1]
            
            self.ngram_counts[ngram] = self.ngram_counts.get(ngram, 0) + 1
            self.context_counts[context] = self.context_counts.get(context, 0) + 1

    def get_ngram_log_prob(self, ngram: str) -> float:
        """
        Returns log P(char | context) using add-alpha (Laplace) smoothing.
        ngram must be of length self.n.
        """
        assert len(ngram) == self.n, f"Ngram must be of length {self.n}, got {len(ngram)}"
        if ngram in self.log_prob_cache:
            return self.log_prob_cache[ngram]
            
        context = ngram[:-1]
        
        ngram_count = self.ngram_counts.get(ngram, 0)
        context_count = self.context_counts.get(context, 0)
        
        # Apply smoothing
        # P(c | context) = (count(context + c) + alpha) / (count(context) + alpha * vocab_size)
        prob = (ngram_count + self.alpha) / (context_count + self.alpha * self.vocab_size)
        log_prob = math.log(prob)
        self.log_prob_cache[ngram] = log_prob
        return log_prob

    def get_log_likelihood(self, text: str) -> float:
        """
        Computes the total log likelihood of the text.
        text is normalized first.
        """
        cleaned = clean_text(text, self.keep_spaces)
        n = self.n
        
        if len(cleaned) < n:
            return 0.0
            
        log_likelihood = 0.0
        for i in range(len(cleaned) - n + 1):
            ngram = cleaned[i:i+n]
            log_likelihood += self.get_ngram_log_prob(ngram)
            
        return log_likelihood

    def save(self, filepath: str):
        """
        Saves the model state to a JSON file.
        """
        data = {
            "n": self.n,
            "keep_spaces": self.keep_spaces,
            "alpha": self.alpha,
            "ngram_counts": self.ngram_counts,
            "context_counts": self.context_counts
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def load(self, filepath: str):
        """
        Loads the model state from a JSON file.
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.n = data["n"]
        self.keep_spaces = data["keep_spaces"]
        self.alpha = data["alpha"]
        self.ngram_counts = data["ngram_counts"]
        self.context_counts = data["context_counts"]
        self.alphabet = ALPHABET_27 if self.keep_spaces else ALPHABET_26
        self.vocab_size = len(self.alphabet)
        self.log_prob_cache.clear()
