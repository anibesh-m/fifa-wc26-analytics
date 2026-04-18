import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

# Final training table containing form + ranking features and target label.
df = pd.read_csv("data/matches_with_rank.csv")

# Feature set chosen to represent team momentum, venue context, and relative strength.
features = ["home_form", "away_form", "neutral", "rank_diff"]
# Binary objective for current classification setup.
target = "home_win_flag"

# Build feature matrix and target vector used by scikit-learn estimators.
X = df[features]
y = df[target]

# Holdout split gives unbiased estimate of out-of-sample performance.
X_train, X_test, y_train, y_test = train_test_split(
    # Fix random_state so demo results are repeatable run to run.
    X, y, test_size=0.2, random_state=42
)

# Train two model families for quick benchmark comparison.
models = {
    # RF captures nonlinear interactions and is easy to interpret via feature importance.
    "RandomForest": RandomForestClassifier(n_estimators=200),
    # XGBoost often improves tabular performance with boosted trees.
    "XGBoost": XGBClassifier(eval_metric="logloss")
}

# Fit, evaluate, and persist each model with the same train/test split.
for name, model in models.items():
    print(f"\nTraining {name}...")
    # Learn patterns from historical matches.
    model.fit(X_train, y_train)
    # Predict on holdout to evaluate generalization.
    preds = model.predict(X_test)
    # Primary metric: proportion of correct predictions.
    acc = accuracy_score(y_test, preds)
    print(f"{name} Accuracy: {acc:.3f}")
    # Class-level precision/recall helps explain win-vs-not-win behavior.
    print(classification_report(y_test, preds))
    # Save trained artifact for simulation and match prediction scripts.
    joblib.dump(model, f"models/{name.lower()}_model.pkl")
    print(f"Model saved at models/{name.lower()}_model.pkl")