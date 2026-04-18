import pandas as pd
from pathlib import Path

# Centralized input path so all downstream scripts read a consistent raw file.
RAW_PATH = Path("data/results.csv")
# Explicit output artifact for cleaned data used by feature engineering.
PROCESSED_PATH = Path("data/matches_cleaned.csv")

def load_raw():
    # Fail early with a clear error to avoid silent downstream failures.
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw file not found: {RAW_PATH.resolve()}")
    # Read once at source so this function is a single responsibility data loader.
    df = pd.read_csv(RAW_PATH)
    return df

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # Parse date to datetime so we can do time filtering and date-derived features.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Remove rows with invalid dates because time-based modeling depends on valid chronology.
    df = df.dropna(subset=["date"])

    # Focus model on modern football era; reduces concept drift from very old match styles.
    df = df[df["date"].dt.year >= 1990]

    # Expose seasonality/time effects as simple model-ready features.
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Add margin and scoring-intensity signals commonly predictive in football outcomes.
    df["goal_diff"] = df["home_score"] - df["away_score"]
    df["total_goals"] = df["home_score"] + df["away_score"]

    # Create a readable multi-class outcome label useful for EDA and reporting.
    def get_result(row):
        # Home scored more goals -> home win.
        if row["home_score"] > row["away_score"]:
            return "home_win"
        # Away scored more goals -> away win.
        elif row["home_score"] < row["away_score"]:
            return "away_win"
        # Equal score -> draw.
        else:
            return "draw"

    # Apply row-level logic to derive canonical match result labels.
    df["result"] = df.apply(get_result, axis=1)

    # Binary target used by current classifiers (1=home win, 0=not home win).
    df["home_win_flag"] = (df["result"] == "home_win").astype(int)

    # Return transformed frame for next pipeline stage.
    return df

def save_processed(df: pd.DataFrame):
    # Ensure output folder exists for first-time runs or clean environments.
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Persist deterministic cleaned dataset for reproducible training.
    df.to_csv(PROCESSED_PATH, index=False)
    # Print absolute path for quick troubleshooting during demos/runs.
    print(f"Saved cleaned data to: {PROCESSED_PATH.resolve()}")
    # Surface row count to sanity-check that filtering did not over-drop records.
    print("Rows:", len(df))
    # Surface schema to verify expected columns exist for downstream scripts.
    print("Columns:", df.columns.tolist())

def main():
    # Runtime logs make step-by-step progress clear to an audience.
    print("Loading raw data...")
    df_raw = load_raw()
    print("Raw rows:", len(df_raw))

    print("Cleaning + engineering basic features...")
    df_clean = basic_clean(df_raw)

    # Show sample records to quickly validate transformation quality.
    print("Preview:")
    print(df_clean.head())

    # Save final preprocessed output used in feature engineering.
    save_processed(df_clean)

if __name__ == "__main__":
    # Standard Python entrypoint guard for script execution.
    main()
