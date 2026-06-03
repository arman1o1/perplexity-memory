import re

ALPHABET_26 = "abcdefghijklmnopqrstuvwxyz"
ALPHABET_27 = ALPHABET_26 + " "

def clean_text(text: str, keep_spaces: bool = True) -> str:
    """
    Normalizes text to lowercase, keeping only a-z (and space if keep_spaces is True).
    Collapses multiple spaces into one.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Replace non-alphabetic chars
    if keep_spaces:
        text = re.sub(r'[^a-z\s]', ' ', text)
        # Collapse whitespace
        text = re.sub(r'\s+', ' ', text)
    else:
        text = re.sub(r'[^a-z]', '', text)
        
    return text.strip()
