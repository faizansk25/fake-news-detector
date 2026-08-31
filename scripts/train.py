"""
Train the Fake News Detector model.

Supports:
- DistilBERT fine-tuning (primary)
- Logistic Regression baseline
- Random Forest baseline

Usage:
    python scripts/train.py
    python scripts/train.py --model distilbert --epochs 5
    python scripts/train.py --model baseline --algo logistic
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def train_distilbert(data_dir: str = "data", epochs: int = 3, batch_size: int = 16):
    """Fine-tune DistilBERT for fake news detection."""
    print("🧠 Training DistilBERT classifier...")

    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import DistilBertTokenizer, get_linear_schedule_with_warmup
        from core.model import FakeNewsClassifier

        # Check for GPU
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  📱 Using device: {device}")

        # Load data
        data_file = f"{data_dir}/synthetic_data.jsonl"
        if not os.path.exists(data_file):
            print("  ⚠️  No training data found. Run `python scripts/download_data.py` first.")
            return None

        texts, labels = [], []
        with open(data_file, "r") as f:
            for line in f:
                item = json.loads(line)
                texts.append(item["text"])
                labels.append(item["label"])

        print(f"  📊 Loaded {len(texts)} samples")

        # Tokenize
        tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

        class NewsDataset(Dataset):
            def __init__(self, texts, labels, tokenizer, max_length=128):
                self.encodings = tokenizer(
                    texts, truncation=True, padding=True,
                    max_length=max_length, return_tensors="pt"
                )
                self.labels = torch.tensor(labels, dtype=torch.long)

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, idx):
                item = {k: v[idx] for k, v in self.encodings.items()}
                item["labels"] = self.labels[idx]
                return item

        dataset = NewsDataset(texts, labels, tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # Initialize model
        model = FakeNewsClassifier(num_classes=2).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
        total_steps = len(dataloader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=0, num_training_steps=total_steps
        )

        # Training loop
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            correct = 0
            total = 0

            for batch in dataloader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                optimizer.zero_grad()
                outputs = model(input_ids, attention_mask)
                loss = torch.nn.functional.cross_entropy(outputs, labels)
                loss.backward()
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                preds = torch.argmax(outputs, dim=-1)
                correct += (preds == labels).sum().item()
                total += len(labels)

            acc = correct / total
            avg_loss = total_loss / len(dataloader)
            print(f"  Epoch {epoch+1}/{epochs} — Loss: {avg_loss:.4f}, Accuracy: {acc:.4f}")

        # Save model
        os.makedirs("models", exist_ok=True)
        model_path = "models/fake_news_detector.pt"
        torch.save(model.state_dict(), model_path)
        print(f"\n  ✅ Model saved to {model_path}")

        return model_path

    except ImportError as e:
        print(f"  ❌ Missing dependency: {e}")
        print("  💡 Run: pip install torch transformers")
        return None


def train_baseline(data_dir: str = "data", algo: str = "logistic"):
    """Train a baseline ML model for comparison."""
    print(f"📊 Training {algo} baseline...")

    try:
        import pandas as pd
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import classification_report, accuracy_score
        from sklearn.model_selection import train_test_split
        import joblib

        # Load data
        data_file = f"{data_dir}/synthetic_data.jsonl"
        if not os.path.exists(data_file):
            print("  ⚠️  No training data found. Run download_data.py first.")
            return None

        texts, labels = [], []
        with open(data_file, "r") as f:
            for line in f:
                item = json.loads(line)
                texts.append(item["text"])
                labels.append(item["label"])

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        # Vectorize
        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        # Train model
        if algo == "logistic":
            model = LogisticRegression(max_iter=1000, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)

        model.fit(X_train_vec, y_train)

        # Evaluate
        y_pred = model.predict(X_test_vec)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"  📊 Accuracy: {accuracy:.4f}")
        print("\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

        # Save model
        os.makedirs("models", exist_ok=True)
        model_path = f"models/baseline_{algo}.joblib"
        joblib.dump({"model": model, "vectorizer": vectorizer}, model_path)
        print(f"\n  ✅ Model saved to {model_path}")

        return model_path

    except ImportError as e:
        print(f"  ❌ Missing dependency: {e}")
        print("  💡 Run: pip install scikit-learn pandas joblib")
        return None


def main():
    parser = argparse.ArgumentParser(description="Train Fake News Detector")
    parser.add_argument(
        "--model",
        choices=["distilbert", "baseline", "all"],
        default="all",
        help="Model to train (default: all)",
    )
    parser.add_argument(
        "--algo",
        choices=["logistic", "random_forest"],
        default="logistic",
        help="Baseline algorithm (default: logistic)",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--data-dir", default="data", help="Data directory")

    args = parser.parse_args()

    print("=" * 50)
    print("📰 Fake News Detector - Model Training")
    print("=" * 50)

    if args.model in ["baseline", "all"]:
        train_baseline(args.data_dir, args.algo)

    if args.model in ["distilbert", "all"]:
        train_distilbert(args.data_dir, args.epochs, args.batch_size)

    print("\n✅ Training complete!")
    print("💡 Run `streamlit run app.py` to test the model.")


if __name__ == "__main__":
    main()
