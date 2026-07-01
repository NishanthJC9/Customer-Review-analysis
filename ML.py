import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB

# =====================================================
# 1. Features and Target
# =====================================================
X = df["review_text"]
y = df["true_sentiment"]

# =====================================================
# 2. Train-Test Split
# =====================================================
x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# =====================================================
# 3. Pipeline
# =====================================================
pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2
        )
    ),
    (
        "model",
        MultinomialNB()
    )
])

# =====================================================
# 4. Hyperparameter Grid
# =====================================================
param_grid = {
    "model__alpha": [0.1, 0.5, 1.0]
}

# =====================================================
# 5. Grid Search
# =====================================================
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1
)

print("Training Naive Bayes Model...\n")

grid.fit(x_train, y_train)

# =====================================================
# 6. Best Model
# =====================================================
best_model = grid.best_estimator_

print("Best Parameters:")
print(grid.best_params_)

print("\nBest Cross Validation F1 Score:")
print(grid.best_score_)

# =====================================================
# 7. Prediction
# =====================================================
y_pred = best_model.predict(x_test)

# =====================================================
# 8. Evaluation
# =====================================================
print("\nTest Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# =====================================================
# 9. Confusion Matrix
# =====================================================
fig, ax = plt.subplots(figsize=(6,6))

ConfusionMatrixDisplay.from_estimator(
    best_model,
    x_test,
    y_test,
    cmap="Blues",
    ax=ax
)

plt.title("Naive Bayes Confusion Matrix")
plt.show()

# =====================================================
# 10. Save Model
# =====================================================
joblib.dump(best_model, "sentiment_naive_bayes.pkl")

print("\nModel saved successfully as 'sentiment_naive_bayes.pkl'")