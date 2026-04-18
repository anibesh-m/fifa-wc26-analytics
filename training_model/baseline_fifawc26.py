import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Baseline dataset before ranking enrichment; useful for simpler benchmark model.
df = pd.read_csv("data/matches_features.csv")

# Baseline features: momentum (form) + venue context.
X = df[["home_form", "away_form", "neutral"]]
# Same binary target as advanced models for apples-to-apples comparison.
y = df["home_win_flag"]

# Standard holdout split to estimate baseline generalization.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistic regression gives an interpretable linear baseline.
model = LogisticRegression()
# Fit coefficients using training subset only.
model.fit(X_train, y_train)

# Generate holdout predictions for objective baseline scoring.
pred = model.predict(X_test)
# Baseline metric kept simple for quick comparison in demos.
acc = accuracy_score(y_test, pred)

print("Baseline Model Accuracy:", acc)
