"""
Download and prepare datasets for Fake News Detection.

Supports:
- LIAR dataset (primary)
- FakeNewsNet (secondary)

Usage:
    python scripts/download_data.py
    python scripts/download_data.py --dataset liar
    python scripts/download_data.py --dataset fakenewsnet
"""

import os
import sys
import argparse
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def download_liar_dataset(data_dir: str = "data"):
    """Download and prepare the LIAR dataset."""
    print("📥 Downloading LIAR dataset...")

    try:
        from datasets import load_dataset

        # Load from HuggingFace Hub
        dataset = load_dataset("liar", trust_remote_code=True)

        # Save to disk
        os.makedirs(data_dir, exist_ok=True)

        for split in ["train", "validation", "test"]:
            split_data = dataset[split]
            split_data.to_json(f"{data_dir}/{split}.jsonl")
            print(f"  ✅ Saved {split}: {len(split_data)} samples")

        # Create a combined CSV for easy loading
        import pandas as pd

        all_data = []
        for split in ["train", "validation", "test"]:
            df = pd.DataFrame(dataset[split])
            df["split"] = split
            all_data.append(df)

        combined = pd.concat(all_data, ignore_index=True)
        combined.to_csv(f"{data_dir}/liar_combined.csv", index=False)
        print(f"\n✅ Total samples: {len(combined)}")
        print(f"📁 Data saved to: {data_dir}/")

        return True

    except ImportError:
        print("❌ 'datasets' package not installed. Run: pip install datasets")
        return False
    except Exception as e:
        print(f"❌ Error downloading LIAR dataset: {e}")
        return False


def download_fakenewsnet(data_dir: str = "data"):
    """Download and prepare FakeNewsNet dataset."""
    print("📥 Downloading FakeNewsNet dataset...")

    try:
        from datasets import load_dataset

        # Try different available splits
        try:
            dataset = load_dataset("GroNLP/fakenewsnet", trust_remote_code=True)
        except Exception:
            # Fallback to a smaller dataset
            dataset = load_dataset("Pulkit/fake-news", trust_remote_code=True)

        os.makedirs(data_dir, exist_ok=True)

        for split in dataset.keys():
            split_data = dataset[split]
            split_data.to_json(f"{data_dir}/fakenewsnet_{split}.jsonl")
            print(f"  ✅ Saved {split}: {len(split_data)} samples")

        return True

    except ImportError:
        print("❌ 'datasets' package not installed. Run: pip install datasets")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Falling back to synthetic data generation...")
        return generate_synthetic_data(data_dir)


def generate_synthetic_data(data_dir: str = "data"):
    """Generate synthetic training data for demo purposes."""
    print("🔧 Generating synthetic training data...")

    import random

    os.makedirs(data_dir, exist_ok=True)

    real_headlines = [
        "Scientists discover new species in deep ocean trench",
        "Local hospital announces expansion of emergency services",
        "University researchers publish findings on climate change",
        "Government announces new infrastructure bill",
        "Stock market closes at record high amid economic optimism",
        "New study reveals benefits of Mediterranean diet",
        "Tech company reports quarterly earnings above expectations",
        "Research team develops breakthrough cancer treatment",
        "City council approves new public transportation project",
        "International summit reaches agreement on trade policies",
        "NASA launches new satellite to study Earth's atmosphere",
        "Local school district receives federal education grant",
        "Hospital performs successful organ transplant surgery",
        "Archaeologists discover ancient civilization ruins",
        "New renewable energy project creates 500 jobs",
        "Study shows exercise improves mental health outcomes",
        "Federal Reserve announces interest rate decision",
        "International space station receives new supplies",
        "Local community center opens new youth program",
        "Research institute publishes annual science report",
    ]

    fake_headlines = [
        "SHOCKING: This one weird trick will change your life forever!",
        "EXPOSED: Government hiding truth about aliens among us",
        "Doctors HATE this miracle cure that cures everything!",
        "You won't believe what this celebrity did last night",
        "URGENT: Share before this gets deleted!!!",
        "SECRET: Rich people don't want you to know this",
        "BREAKING: Miracle weight loss pill discovered",
        "EXPOSED: The truth about vaccines they're hiding",
        "SHOCKING: Celebrity death hoax spreads online",
        "CONSPIRACY: Flat earth scientists reveal the truth",
        "URGENT: Send money now or lose everything",
        "Miracle cure for all diseases found in common food",
        "Doctors baffled by this natural remedy",
        "EXPOSED: Secret society controls world events",
        "BREAKING: Millionaire reveals secret to instant wealth",
        "SHOCKING: New study proves coffee cures cancer",
        "CONSPIRACY: Moon landing was faked, evidence revealed",
        "EXPOSED: Government controlling weather patterns",
        "URGENT: This food is killing you slowly",
        "Miracle supplement that makes you look 20 years younger",
    ]

    data = []
    for headline in real_headlines:
        data.append({"label": 0, "text": headline})
    for headline in fake_headlines:
        data.append({"label": 1, "text": headline})

    # Shuffle
    random.shuffle(data)

    # Save
    import json

    with open(f"{data_dir}/synthetic_data.jsonl", "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    print(f"  ✅ Generated {len(data)} synthetic samples")
    print(f"📁 Data saved to: {data_dir}/synthetic_data.jsonl")
    return True


def main():
    parser = argparse.ArgumentParser(description="Download fake news detection datasets")
    parser.add_argument(
        "--dataset",
        choices=["liar", "fakenewsnet", "synthetic", "all"],
        default="liar",
        help="Dataset to download (default: liar)",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory to save data (default: data)",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("📰 Fake News Detector - Data Downloader")
    print("=" * 50)

    if args.dataset == "liar":
        download_liar_dataset(args.data_dir)
    elif args.dataset == "fakenewsnet":
        download_fakenewsnet(args.data_dir)
    elif args.dataset == "synthetic":
        generate_synthetic_data(args.data_dir)
    elif args.dataset == "all":
        download_liar_dataset(args.data_dir)
        download_fakenewsnet(args.data_dir)
        generate_synthetic_data(args.data_dir)

    print("\n✅ Done! Run `python scripts/train.py` to train the model.")


if __name__ == "__main__":
    main()
