import random
import math
from typing import Dict, Set, Generator, Tuple
from src.utils import ALPHABET_26, ALPHABET_27
from src.cipher import decrypt
from src.language_model import CharacterNGramModel

class MCMCDecrypter:
    def __init__(self, language_model: CharacterNGramModel):
        self.lm = language_model
        self.keep_spaces = language_model.keep_spaces
        self.alphabet = ALPHABET_27 if self.keep_spaces else ALPHABET_26

    def generate_initial_key(self, ciphertext: str, pinned_mappings: Dict[str, str] = None) -> Dict[str, str]:
        """
        Generates an initial decryption key (mapping ciphertext -> plaintext).
        Ensures pinned mappings are respected.
        """
        if pinned_mappings is None:
            pinned_mappings = {}
        # Clean mappings to ensure only characters in alphabet are processed
        pinned_mappings = {c: p for c, p in pinned_mappings.items() if c in self.alphabet and p in self.alphabet}
            
        # Ciphertext chars present in alphabet
        cipher_chars = sorted(list(self.alphabet))
        
        # Remaining plain characters to map
        pinned_plains = set(pinned_mappings.values())
        available_plains = [p for p in self.alphabet if p not in pinned_plains]
        random.shuffle(available_plains)
        
        decryption_key = {}
        # Apply pinned mappings
        for c, p in pinned_mappings.items():
            decryption_key[c] = p
            
        # Distribute remaining plain characters to unpinned cipher characters
        plain_idx = 0
        for c in cipher_chars:
            if c not in decryption_key:
                decryption_key[c] = available_plains[plain_idx]
                plain_idx += 1
                
        return decryption_key

    def propose_swap(self, key: Dict[str, str], pinned_mappings: Dict[str, str] = None) -> Dict[str, str]:
        """
        Proposes a new decryption key by swapping the decrypted values of two unpinned characters.
        """
        if pinned_mappings is None:
            pinned_mappings = {}
        # Clean mappings to ensure only characters in alphabet are processed
        pinned_mappings = {c: p for c, p in pinned_mappings.items() if c in self.alphabet and p in self.alphabet}
            
        # Get list of ciphertext characters that are NOT pinned
        swappable_ciphers = [c for c in key.keys() if c not in pinned_mappings]
        
        if len(swappable_ciphers) < 2:
            return key.copy()  # Not enough swappable chars
            
        # Pick two random distinct characters to swap
        c1, c2 = random.sample(swappable_ciphers, 2)
        
        new_key = key.copy()
        new_key[c1], new_key[c2] = new_key[c2], new_key[c1]
        
        return new_key

    def crack_generator(
        self,
        ciphertext: str,
        iterations: int = 10000,
        initial_temp: float = 1.0,
        cooling_rate: float = 0.9995,
        pinned_mappings: Dict[str, str] = None,
        yield_interval: int = 100
    ) -> Generator[Dict, None, Tuple[Dict[str, str], float]]:
        """
        Runs the MCMC Simulated Annealing solver.
        Yields periodic status dictionaries for visualization.
        Returns the best decryption key and its log-likelihood score.
        """
        if pinned_mappings is None:
            pinned_mappings = {}

        # 1. Initialize
        current_key = self.generate_initial_key(ciphertext, pinned_mappings)
        current_decryption = decrypt(ciphertext, current_key)
        current_score = self.lm.get_log_likelihood(current_decryption)
        
        best_key = current_key.copy()
        best_score = current_score
        
        temp = initial_temp
        
        for step in range(1, iterations + 1):
            # Propose a key swap
            proposed_key = self.propose_swap(current_key, pinned_mappings)
            proposed_decryption = decrypt(ciphertext, proposed_key)
            proposed_score = self.lm.get_log_likelihood(proposed_decryption)
            
            # Acceptance probability
            delta = proposed_score - current_score
            accept = False
            
            if delta > 0:
                accept = True
            else:
                # Metropolis-Hastings criterion under simulated annealing temperature
                try:
                    prob = math.exp(delta / temp) if temp > 0 else 0.0
                except OverflowError:
                    prob = 0.0
                if random.random() < prob:
                    accept = True
                    
            if accept:
                current_key = proposed_key
                current_score = proposed_score
                
                # Check if it's the best so far
                if current_score > best_score:
                    best_score = current_score
                    best_key = current_key.copy()
            
            # Cool down
            temp *= cooling_rate
            
            # Periodically yield progress
            if step == 1 or step % yield_interval == 0 or step == iterations:
                yield {
                    "step": step,
                    "temp": temp,
                    "score": current_score,
                    "best_score": best_score,
                    "decrypted": decrypt(ciphertext, best_key),
                    "current_decrypted": decrypt(ciphertext, current_key),
                    "best_key": best_key,
                    "current_key": current_key
                }
                
        return best_key, best_score
