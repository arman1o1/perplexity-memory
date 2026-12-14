"""Perplexity Memory: Substitution cipher cracking via N-gram perplexity minimization."""

from perplexity_memory.cipher import decrypt, encrypt, generate_key, get_decryption_key
from perplexity_memory.language_model import CharacterNGramModel
from perplexity_memory.solver import CrackResult, CrackUpdate, MCMCDecrypter
from perplexity_memory.utils import ALPHABET_26, ALPHABET_27, clean_text, sanitize_ciphertext

__version__ = "0.2.0"

__all__ = [
    "ALPHABET_26",
    "ALPHABET_27",
    "CharacterNGramModel",
    "CrackResult",
    "CrackUpdate",
    "MCMCDecrypter",
    "__version__",
    "clean_text",
    "decrypt",
    "encrypt",
    "generate_key",
    "get_decryption_key",
    "sanitize_ciphertext",
]
