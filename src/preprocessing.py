import re

def normalize_text(text: str) -> str:
    """
    Normalizes text by converting to lowercase, removing punctuation, 
    and standardizing whitespace.

    Args:
        text: The input string (e.g., product title).

    Returns:
        The cleaned and normalized string.
    """
    # Convert to lowercase
    text = text.lower()
    
    # Replace any character that is not a letter, number, or whitespace with a single space
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    
    # Replace multiple spaces with a single space and remove leading/trailing whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    return text
