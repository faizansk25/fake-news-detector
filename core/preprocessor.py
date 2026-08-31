"""Text Preprocessor — Clean and prepare text for classification."""

import re
import string
from typing import List


class TextPreprocessor:
    """Clean and preprocess news text for model input."""

    # Common fake news patterns
    SENSATIONAL_PATTERNS = [
        r"you won't believe",
        r"shocking",
        r"secret",
        r"doctors don't want you to know",
        r"miracle",
        r"cure",
        r"EXPOSED",
        r"this is what they don't tell you",
    ]

    def clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        # Lowercase
        text = text.lower()
        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", "[URL]", text)
        # Remove email addresses
        text = re.sub(r"\S+@\S+", "[EMAIL]", text)
        # Remove special characters (keep basic punctuation)
        text = re.sub(r"[^a-zA-Z0-9\s.,!?;:'\"-]", " ", text)
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def extract_features(self, text: str) -> dict:
        """
        Extract handcrafted features that complement transformer embeddings.
        These capture patterns transformers might miss.
        """
        features = {
            "text_length": len(text),
            "word_count": len(text.split()),
            "avg_word_length": sum(len(w) for w in text.split()) / max(len(text.split()), 1),
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "uppercase_ratio": sum(1 for c in text if c.isupper()) / max(len(text), 1),
            "has_url": 1 if re.search(r"http|www", text.lower()) else 0,
            "sensational_words": sum(
                1 for pattern in self.SENSATIONAL_PATTERNS
                if re.search(pattern, text.lower())
            ),
        }
        return features

    def batch_clean(self, texts: List[str]) -> List[str]:
        """Clean a batch of texts."""
        return [self.clean_text(t) for t in texts]
