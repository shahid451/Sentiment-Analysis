# 😊 Sentiment Analysis Project — AI-Powered Sentiment Analysis System

## 📋 Overview
Machine Learning system to classify customer reviews as **Positive**, **Negative**, or **Neutral**.
Problem: thousands of reviews manually padhna slow hai. Solution: NLP pipeline — raw text → preprocessing → TF-IDF → ML classifier → Streamlit app.

> ⚠️ Honest note (viva me ye bolna zaroori hai): Is diye gaye dataset par accuracy **100%** aayi hai.
> Ye real-world performance nahi hai. Dataset synthetic / template-based lagta hai — har sentiment ke
> reviews me alag-alag fixed phrases repeat hote hai (e.g. Positive me "exceeded my expectations",
> Negative me "would not buy it again"). Isliye model patterns aasani se seekh leta hai.
> Real customer reviews par accuracy isse kaafi kam hogi. Isliye report me sirf accuracy mat dikhao,
> confusion matrix + limitation bhi dikhao.

## 📊 Dataset
- **Size:** 10,000 reviews — `data/reviews.csv` (original file: `month_2_sentiment_analysis_dataset_10000.csv`)
- **Columns:** `review_id`, `review_text`, `sentiment`, `category`, `source`
- **Target:** `sentiment` — Positive 3334, Negative 3333, Neutral 3333 (perfectly balanced)
- **Missing values:** 0 | **Duplicates:** 0
- **Categories:** Travel, Clothing, Sports, Beauty, Home & Kitchen, Books, etc.
- **Sources:** Online Store, Customer Survey, Website, Mobile App

## 🗂 Project Structure
```
sentiment-analysis/
├── data/
│   └── reviews.csv
├── notebooks/
│   └── sentiment_analysis.ipynb
├── models/
│   ├── sentiment_pipeline.pkl
│   ├── sentiment_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrix.png
├── app.py
├── requirements.txt
├── EVALUATION_REPORT.md
└── README.md
```

## 🔄 Workflow (PDF Section 3 ke 9 steps)
1. **Data Understanding & Cleaning** — load, `info()`, missing/duplicates check (yahan 0 mile)
2. **EDA** — sentiment distribution (balanced), review length / word count by sentiment
3. **Text Preprocessing** — har step ka reason:
   - Lowercase → "Great" aur "great" ek hi word bane
   - Punctuation hatana → "amazing!" aur "amazing" same
   - Numbers hatana → numbers sentiment nahi batate
   - Stopwords hatana ("the, is, a") → ye har review me hote hai, signal nahi dete
   - Lemmatization → "loved / loving" → "love", vocabulary chhota hota hai
4. **Feature Extraction** — **TF-IDF (Bag of Words se better)**: common words ka weight kam,
   rare-but-meaningful words ("amazing", "terrible") ka weight zyada. `max_features=5000, ngram_range=(1,2)`
5. **Model Training** — Naive Bayes, Logistic Regression, SVM, Random Forest — sabki comparison
6. **Evaluation** — Accuracy, Precision, Recall, F1 + Confusion Matrix
7. **Cross-Validation & Tuning** — 3/5-fold CV + GridSearchCV
8. **Pipeline & Serialization** — TF-IDF + classifier ek `Pipeline` me, `pickle` se save
9. **Streamlit App** — review likho → sentiment + confidence/probability

## 🤖 Results (Test set: 2000 reviews, Train: 8000)
| Model | CV Accuracy | Test Accuracy | F1-Score |
|---|---|---|---|
| Naive Bayes | 1.0000 | 1.0000 | 1.0000 |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 |
| SVM | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 |

**Final model:** Naive Bayes (tuned) — `GridSearchCV` best params: `alpha=0.1, max_features=3000, ngram_range=(1,1)`
**Final:** Accuracy 1.00, Precision 1.00, Recall 1.00, F1 1.00. Confusion matrix diagonal hai (koi misclassification nahi).
Final model Naive Bayes isliye chuna: sabse fast, sabse simple, text classification par strong baseline,
aur is dataset par baaki models ke barabar result — isliye complex model (SVM/RF) ka koi fayda nahi.

## ⚙ Setup
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt'); nltk.download('omw-1.4')"
```

## ▶️ Run
```bash
# Notebook (training)
jupyter notebook notebooks/sentiment_analysis.ipynb
# Run All cells -> models/sentiment_pipeline.pkl ban jayega

# App
streamlit run app.py
```

## ❓ Common Errors
- **Model file not found** → pehle notebook ke saare cells run karo
- **NLTK error** → Cell 2 / upar wala nltk.download command chalao
- **FileNotFoundError: ../data/reviews.csv** → notebook `notebooks/` folder ke andar se hi chalao, Desktop se nahi
- **App galat predict kare** → app.py me `preprocess_text()` mat hatana — model cleaned text par train hua hai
