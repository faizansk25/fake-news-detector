"""Fake News Classifier — DistilBERT-based model for misinformation detection."""

from typing import Dict, Any
import torch
from torch import nn
from transformers import DistilBertTokenizer, DistilBertModel


class FakeNewsClassifier(nn.Module):
    """
    DistilBERT-based classifier for fake news detection.

    Architecture:
    - DistilBERT base (66M params, 40% faster than BERT)
    - Dropout layer for regularization
    - Linear classification head
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        self.distilbert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.distilbert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits = self.classifier(cls_output)
        return logits


class FakeNewsPredictor:
    """
    High-level predictor that wraps the model with tokenization
    and preprocessing.
    """

    LABELS = {0: "REAL", 1: "FAKE"}

    def __init__(self, model_path: str = None):
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        self.model = FakeNewsClassifier(num_classes=2)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict if news is real or fake.

        Returns dict with label, confidence, and probabilities.
        """
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(encoding["input_ids"], encoding["attention_mask"])
            probs = torch.softmax(logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred].item()

        return {
            "label": self.LABELS[pred],
            "confidence": round(confidence, 4),
            "probabilities": {
                "REAL": round(probs[0][0].item(), 4),
                "FAKE": round(probs[0][1].item(), 4),
            },
        }

    def predict_batch(self, texts: list) -> list:
        """Predict for multiple texts."""
        return [self.predict(text) for text in texts]
