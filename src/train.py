"""Train and evaluate a logistic regression model that predicts
whether a patient will miss (no-show) a medical appointment.

Input:  data/clean.csv (output of src/etl.py)
Output: models/model.joblib, models/columns.joblib
"""

import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

# ---------- 1. Load data ----------
df = pd.read_csv("data/clean.csv")
X = df.drop(columns=["target"])  # features
y = df["target"]                 # label: 1 = no-show, 0 = attended

# ---------- 2. Encode categorical features ----------
# Gender and Neighbourhood are text; the model needs numeric input.
# drop_first=True avoids redundant (perfectly correlated) dummy columns.
X = pd.get_dummies(X, drop_first=True, dtype=int)
print("X shape:", X.shape)

# ---------- 3. Train/test split ----------
# 80% for training, 20% held out for evaluation.
# stratify=y keeps the no-show rate (~20%) the same in both sets.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("train:", X_train.shape, "test:", X_test.shape)

# ---------- 4. Train the model ----------
# class_weight="balanced" compensates for the class imbalance
# (no-shows are only ~20% of the data).
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, y_train)
print("model trained")

# ---------- 5. Evaluate on the test set ----------
y_pred = model.predict(X_test)               # hard prediction: 0 or 1
y_proba = model.predict_proba(X_test)[:, 1]  # probability of no-show

# Baseline: accuracy of a model that always predicts "attended" (0).
print("Baseline accuracy (always 'attended'):", round(1 - y_test.mean(), 3))

print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 3))

# ---------- 6. Save the model for the API ----------
# The column order must be saved too, so the API can build inputs
# in exactly the same layout the model was trained on.
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.joblib")
joblib.dump(list(X.columns), "models/columns.joblib")
print("model saved")