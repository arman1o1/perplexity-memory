import random
from typing import Dict
from src.utils import ALPHABET_26, ALPHABET_27, clean_text

def generate_key(keep_spaces: bool = True) -> Dict[str, str]:
    """
    Generates a random bijective substitution key.
    Maps each character in alphabet to a random permutation of alphabet.
    """
    alphabet = ALPHABET_27 if keep_spaces else ALPHABET_26
    shuffled = list(alphabet)
    random.shuffle(shuffled)
    return {p: c for p, c in zip(alphabet, shuffled)}

def get_decryption_key(encryption_key: Dict[str, str]) -> Dict[str, str]:
    """
    Inverts the encryption key mapping to get the decryption key.
    """
    return {c: p for p, c in encryption_key.items()}

def encrypt(text: str, key: Dict[str, str], keep_spaces: bool = True) -> str:
    """
    Normalizes text and encrypts it using the provided key mapping.
    """
    cleaned = clean_text(text, keep_spaces=keep_spaces)
    encrypted_chars = [key.get(char, char) for char in cleaned]
    return "".join(encrypted_chars)

def decrypt(text: str, decryption_key: Dict[str, str]) -> str:
    """
    Decrypts the ciphertext using the decryption key mapping.
    Characters not in the key mapping are left as-is.
    """
    decrypted_chars = [decryption_key.get(char, char) for char in text]
    return "".join(decrypted_chars)
