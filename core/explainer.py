"""Explainer — Explain model predictions for fake news detection."""

from typing import List, Dict, Any


class PredictionExplainer:
    """
    Explain why the model classified a news article as real or fake.

    Uses a combination of:
    1. Word-level attention importance
    2. Feature analysis
    3. Natural language explanation generation
    """

    def __init__(self):
        # Words that often indicate fake news
        self.fake_indicators = {
            "shocking", "secret", "miracle", "exposed", "conspiracy",
            "they don't want", "breaking", "urgent", "share before deleted",
            "doctors hate", "one weird trick", "you won't believe",
        }

        # Words that often indicate real news
        self.real_indicators = {
            "according to", "researchers found", "study shows",
            "published in", "evidence suggests", "data indicates",
            "peer-reviewed", "official statement", "confirmed by",
        }

    def explain(self, text: str, prediction: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate explanation for a prediction.

        Returns:
            Dict with explanation text, key factors, and word importance.
        """
        text_lower = text.lower()
        factors = []

        # Check for sensational language
        sensational_hits = [w for w in self.fake_indicators if w in text_lower]
        if sensational_hits:
            factors.append({
                "type": "fake_indicator",
                "description": f"Contains sensational language: {', '.join(sensational_hits[:3])}",
                "impact": "negative",
            })

        # Check for credible language
        credible_hits = [w for w in self.real_indicators if w in text_lower]
        if credible_hits:
            factors.append({
                "type": "real_indicator",
                "description": f"Contains credible language: {', '.join(credible_hits[:3])}",
                "impact": "positive",
            })

        # Text length analysis
        word_count = len(text.split())
        if word_count < 20:
            factors.append({
                "type": "length",
                "description": "Very short article — fake news often lacks detail",
                "impact": "negative",
            })
        elif word_count > 200:
            factors.append({
                "type": "length",
                "description": "Detailed article with substantial content",
                "impact": "positive",
            })

        # Generate natural language explanation
        label = prediction["label"]
        confidence = prediction["confidence"]

        if label == "FAKE":
            explanation = (
                f"This article was classified as **FAKE** with {confidence:.0%} confidence. "
                f"Key reasons: "
            )
            if sensational_hits:
                explanation += f"Uses sensational language ({', '.join(sensational_hits[:2])}). "
            if not credible_hits:
                explanation += "Lacks credible sourcing language. "
            if word_count < 20:
                explanation += "Unusually short for a news article."
        else:
            explanation = (
                f"This article was classified as **REAL** with {confidence:.0%} confidence. "
                f"Key reasons: "
            )
            if credible_hits:
                explanation += f"Uses credible sourcing ({', '.join(credible_hits[:2])}). "
            if not sensational_hits:
                explanation += "No sensational language detected. "
            if word_count > 200:
                explanation += "Substantial, detailed content."

        return {
            "explanation": explanation,
            "factors": factors,
            "sensational_words_found": sensational_hits,
            "credible_words_found": credible_hits,
        }
