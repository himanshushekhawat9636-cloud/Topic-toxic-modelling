import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = set(ENGLISH_STOP_WORDS)


def clean_text(text):
    """Return a list of cleaned tokens."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)   # remove urls
    text = re.sub(r"\S+@\S+", " ", text)          # remove emails
    text = re.sub(r"[^a-z\s]", " ", text)         # keep only letters
    return [w for w in text.split() if w not in STOP_WORDS and len(w) > 2]