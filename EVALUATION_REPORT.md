# Evaluation Report — Sentiment Analysis

## 1. Dataset
10,000 reviews, 5 columns, 0 missing, 0 duplicates. Target perfectly balanced: Positive 3334 / Negative 3333 / Neutral 3333.

## 2. Model Comparison (Test = 2000)
| Model | CV Acc | Test Acc | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Naive Bayes | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Logistic Regression | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| SVM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Random Forest | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## 3. Final Model
Naive Bayes + TF-IDF, GridSearchCV best: alpha=0.1, max_features=3000, ngram_range=(1,1).
Classification report (test): har class precision/recall/F1 = 1.00.
Confusion matrix (rows=True, cols=Predicted, order Negative/Neutral/Positive):
[[667, 0, 0], [0, 666, 0], [0, 0, 667]]

## 4. Why 100%? — Critical Interpretation (Viva me ye bolo)
- Dataset ke reviews short (avg ~95 chars) aur template-based hai — har sentiment ke fixed phrases repeat hote hai.
- Isliye TF-IDF features se classes perfectly separable ho jaati hai. Ye model ki greatness nahi, dataset ki simplicity hai.
- Real-world reviews (sarcasm, mixed sentiment, typos, Hinglish) par ye model itna achha nahi chalega.
- Isliye: (a) 100% ko overclaim mat karo, (b) limitation README/report me likha hai, (c) future work: real reviews, sarcasm handling, train/test ko time/category se split karna.

## 5. Justification for Final Model
Sab models barabar hai → simplest + fastest (Naive Bayes) chuna. Occam's Razor: jab result same ho, complex model ka koi fayda nahi. SVM slow hai, Random Forest heavy hai, Logistic Regression bhi valid second choice hai.

## 6. Metrics — Matlab
- Accuracy: kitne % sahi | Precision: "Positive bola, kitni baar sahi tha" | Recall: "Asli Positive me se kitne pakde" | F1: Precision+Recall ka balance | Confusion Matrix: kaunsi class kisme confuse hui (yahan koi confusion nahi).
- Cross-validation: data ke alag-alag parts par test karke overfitting check karte hai.
- GridSearch: best hyperparameters dhoondhna (alpha, max_features, ngram_range).
