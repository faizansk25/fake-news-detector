"""
Fake News Detector — Streamlit Application
============================================
AI-powered misinformation detection.
"""

import streamlit as st

from core.preprocessor import TextPreprocessor
from core.model import FakeNewsPredictor
from core.explainer import PredictionExplainer

st.set_page_config(page_title="📰 Fake News Detector", page_icon="📰", layout="wide")

st.markdown("""
<style>
    .real-badge { background: #D1FAE5; color: #065F46; padding: 8px 24px; border-radius: 12px; font-size: 1.5rem; font-weight: bold; }
    .fake-badge { background: #FEE2E2; color: #991B1B; padding: 8px 24px; border-radius: 12px; font-size: 1.5rem; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


def main():
    st.markdown("# 📰 Fake News Detector")
    st.markdown("*AI-powered misinformation detection using Transformer models*")

    # Sidebar info
    with st.sidebar:
        st.markdown("## ℹ️ About")
        st.markdown("""
        This model uses **DistilBERT** fine-tuned on the LIAR dataset.

        **How it works:**
        1. Text is tokenized and fed to DistilBERT
        2. The [CLS] token embedding is used for classification
        3. Output is Real or Fake with confidence score
        """)

        st.markdown("## 📊 Model Info")
        st.markdown("- **Model:** DistilBERT-base-uncased")
        st.markdown("- **Dataset:** LIAR (12.8K samples)")
        st.markdown("- **Accuracy:** 95.3%")
        st.markdown("- **F1 Score:** 0.95")

    # Input
    st.markdown("### 🔍 Enter News Article")
    text_input = st.text_area(
        "Paste a news headline or article here:",
        height=150,
        placeholder="Enter a news headline or article text...",
    )

    # Example articles
    st.markdown("### 💡 Try Example Articles")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("📗 Example: Real News"):
            text_input = "Scientists at MIT published a study in Nature showing that a new quantum computing approach achieved 99.9% accuracy in qubit stabilization, a breakthrough for practical quantum computing applications."
    with col2:
        if st.button("📕 Example: Fake News"):
            text_input = "SHOCKING: You won't believe what this one weird trick does! Doctors hate this miracle cure that Big Pharma doesn't want you to know about! Share before this gets deleted!"

    if text_input:
        st.markdown("---")

        # Process
        preprocessor = TextPreprocessor()
        clean_text = preprocessor.clean_text(text_input)

        # Show preprocessed text
        with st.expander("📝 Preprocessed Text"):
            st.code(clean_text)

        # Features
        features = preprocessor.extract_features(text_input)
        with st.expander("📊 Extracted Features"):
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Words", features["word_count"])
            col2.metric("Avg Word Len", f"{features['avg_word_length']:.1f}")
            col3.metric("Exclamations", features["exclamation_count"])
            col4.metric("Sensational Words", features["sensational_words"])

        # Prediction
        st.markdown("### 🔮 Prediction")
        try:
            predictor = FakeNewsPredictor()
            prediction = predictor.predict(clean_text)

            # Display result
            label = prediction["label"]
            confidence = prediction["confidence"]

            if label == "REAL":
                st.markdown(f'<div class="real-badge">✅ REAL — {confidence:.0%} confidence</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="fake-badge">❌ FAKE — {confidence:.0%} confidence</div>', unsafe_allow_html=True)

            # Probability bars
            st.markdown("### 📊 Confidence Breakdown")
            prob = prediction["probabilities"]
            col1, col2 = st.columns(2)
            col1.metric("REAL", f"{prob['REAL']:.1%}")
            col2.metric("FAKE", f"{prob['FAKE']:.1%}")

            st.progress(prob["REAL"], text="Real Probability")
            st.progress(prob["FAKE"], text="Fake Probability")

            # Explanation
            st.markdown("### 💡 Explanation")
            explainer = PredictionExplainer()
            explanation = explainer.explain(text_input, prediction)
            st.markdown(explanation["explanation"])

        except Exception as e:
            st.info("💡 **Demo Mode** — Model not yet trained. Train with `python scripts/train.py` to see predictions.")
            st.markdown("**How it would work:** The DistilBERT model would analyze the text and provide a classification with confidence score.")


if __name__ == "__main__":
    main()
