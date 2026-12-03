"""
Streamlit Sentiment Analysis App
Run: streamlit run app.py
IMPORTANT: Model was trained on CLEANED text (lowercase, no punctuation/
numbers, no stopwords, lemmatized). So app.py MUST apply the SAME
preprocess_text() before predict(), otherwise train/test mismatch hoga.
"""
import streamlit as st
import pickle
import pandas as pd
import os
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# --- Same preprocessing as notebook Cell 7 ---
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = " ".join(text.split())
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

st.set_page_config(page_title="Sentiment Analysis", page_icon="😊", layout="centered")

@st.cache_resource
def load_model():
    model_path = "models/sentiment_pipeline.pkl"
    if not os.path.exists(model_path):
        st.error("❌ Model file not found! Pehle notebook ke saare cells run karo.")
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

model = load_model()

def main():
    st.title("😊 Sentiment Analysis App")
    st.write("Enter a review and I'll predict if it's Positive, Negative, or Neutral!")
    st.markdown("---")
    review_text = st.text_area("📝 Enter your review:", height=120,
        placeholder="Type your review here... (e.g. 'This product is amazing!')")
    if st.button("🔍 Analyze Sentiment", use_container_width=True):
        if not review_text.strip():
            st.warning("⚠ Please enter a review first!")
        elif model is None:
            st.error("Model not loaded!")
        else:
            cleaned = preprocess_text(review_text)
            prediction = model.predict([cleaned])[0]
            probabilities = model.predict_proba([cleaned])[0]
            st.markdown("---")
            st.subheader("📈 Result:")
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("### Sentiment:")
                if prediction == "Positive":
                    st.success(f"# 😊 {prediction}")
                elif prediction == "Negative":
                    st.error(f"# 😞 {prediction}")
                else:
                    st.info(f"# 😐 {prediction}")
            with col2:
                st.markdown("### Confidence:")
                st.metric("Score", f"{max(probabilities):.1%}")
            st.markdown("---")
            st.subheader("📊 Probability Breakdown:")
            prob_df = pd.DataFrame({"Sentiment": model.classes_, "Probability": probabilities}).set_index("Sentiment")
            st.bar_chart(prob_df)
            cols = st.columns(3)
            for idx, sentiment in enumerate(model.classes_):
                with cols[idx]:
                    emoji = "😊" if sentiment == "Positive" else "😐" if sentiment == "Neutral" else "😞"
                    st.metric(label=f"{emoji} {sentiment}", value=f"{probabilities[idx]:.1%}")
    st.sidebar.header("📊 About")
    st.sidebar.info("This app uses Machine Learning to classify reviews into:\n- 😊 Positive\n- 😐 Neutral\n- 😞 Negative\n\nModel: TF-IDF + Naive Bayes (tuned)\nDataset: 10,000 reviews")

if __name__ == "__main__":
    main()
