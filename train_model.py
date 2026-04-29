"""
train_model.py
==============
Trains the best Gradient Boosting classifier on Driver_Behavior_Realistic.csv
and saves the full sklearn Pipeline (StandardScaler + GradientBoostingClassifier)
along with the LabelEncoder to 'model.pkl'.

Run:
    python3 train_model.py
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import os

# ─── Config ────────────────────────────────────────────────────────────────────
CSV_PATH   = os.path.join(os.path.dirname(__file__), "Driver_Behavior_Realistic.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

# Best hyperparameters from GridSearchCV
BEST_PARAMS = {
    "n_estimators" : 200,
    "max_depth"    : 5,
    "learning_rate": 0.1,
    "random_state" : 42,
}

FEATURE_COLS = [
    "speed_kmph",
    "accel_x",
    "accel_y",
    "brake_pressure",
    "steering_angle",
    "throttle",
    "lane_deviation",
    "phone_usage",
    "headway_distance",
    "reaction_time",
]
TARGET_COL = "behavior_label"

# ─── Load Data ─────────────────────────────────────────────────────────────────
print("Loading dataset …")
df = pd.read_csv(CSV_PATH)
print(f"  Shape: {df.shape}")
print(f"  Classes: {df[TARGET_COL].unique()}")

X = df[FEATURE_COLS]
y = df[TARGET_COL]

# ─── Encode Labels ─────────────────────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)
print(f"\nLabel encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ─── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
print(f"\nTrain samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# ─── Build Pipeline ────────────────────────────────────────────────────────────
pipeline = Pipeline([
    ("classifier", GradientBoostingClassifier(**BEST_PARAMS)),
])

print("\nTraining model …")
pipeline.fit(X_train, y_train)

# ─── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = pipeline.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
f1     = f1_score(y_test, y_pred, average="weighted")

print(f"\n{'='*50}")
print(f"  Test Accuracy  : {acc:.4f}")
print(f"  Weighted F1    : {f1:.4f}")
print(f"{'='*50}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# ─── Save ──────────────────────────────────────────────────────────────────────
model_bundle = {
    "pipeline"     : pipeline,
    "label_encoder": le,
    "feature_cols" : FEATURE_COLS,
    "classes"      : list(le.classes_),
    "metrics"      : {"accuracy": round(acc, 4), "f1_score": round(f1, 4)},
}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model_bundle, f)

print(f"\n✅  Model saved → {MODEL_PATH}")
print(f"   Bundle keys: {list(model_bundle.keys())}")
