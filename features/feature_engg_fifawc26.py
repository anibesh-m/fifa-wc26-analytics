import pandas as pd
from pathlib import Path

# Cleaned match-level input from preprocessing stage.
INPUT_PATH = Path("data/matches_cleaned.csv")
# Feature-rich output consumed by model training.
OUTPUT_PATH = Path("data/matches_features.csv")

def compute_form(df):
    # Sort by date so "form" uses only past matches, not future leakage.
    df = df.sort_values("date")
    # Initialize feature columns before iterative calculation.
    df["home_form"] = 0.0
    df["away_form"] = 0.0

    # In-memory history: each team maps to sequence of binary win outcomes.
    team_results = {}

    # Iterate chronologically to build rolling form features match by match.
    for idx, row in df.iterrows():
        # Team names used as keys into historical performance dictionary.
        home = row["home_team"]
        away = row["away_team"]

        # Home form = prior win ratio; slices to last 5 for recency bias.
        df.at[idx, "home_form"] = sum(team_results.get(home, [])[-5:]) / max(1, len(team_results.get(home, [])))
        # Away form computed with identical logic for symmetry and comparability.
        df.at[idx, "away_form"] = sum(team_results.get(away, [])[-5:]) / max(1, len(team_results.get(away, [])))

        # Update home history after feature calc to avoid current-match leakage.
        team_results.setdefault(home, []).append(1 if row["result"] == "home_win" else 0)
        # Update away history with away-win indicator using same binary framing.
        team_results.setdefault(away, []).append(1 if row["result"] == "away_win" else 0)

    # Return frame with newly engineered rolling form features.
    return df

def main():
    # Load cleaned data that already contains labels/basic engineered fields.
    df = pd.read_csv(INPUT_PATH)
    # Add temporal form features before training.
    df = compute_form(df)
    # Persist deterministic feature artifact used by train scripts.
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Feature file saved: {OUTPUT_PATH}")

if __name__ == "__main__":
    # Entrypoint guard for script usability and safe imports.
    main()
