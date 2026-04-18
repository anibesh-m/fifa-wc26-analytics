import pandas as pd
from pathlib import Path

# Match-level feature table generated before ranking enrichment.
MATCHES_PATH = Path("data/matches_features.csv")
# Cleaned ranking snapshots aligned by team/date.
RANK_PATH = Path("data/fifa_ranking_clean.csv")
# Final model-training table with ranking features added.
OUTPUT_PATH = Path("data/matches_with_rank.csv")

def merge_rankings():
    # Load both inputs explicitly so merge logic is transparent and reproducible.
    matches = pd.read_csv(MATCHES_PATH)
    ranking = pd.read_csv(RANK_PATH)

    # Convert both date columns to datetime; merge_asof requires ordered datetimes.
    matches["date"] = pd.to_datetime(matches["date"])
    ranking["date"] = pd.to_datetime(ranking["date"])

    # Pre-sort chronologically to support backward-looking "latest known rank" joins.
    matches = matches.sort_values("date")
    ranking = ranking.sort_values("date")

    # Prepare ranking table for home-side join by renaming columns to avoid collisions.
    home_ranking = ranking.rename(columns={"team": "home_team", "rank": "home_rank", "total_points": "home_points"})
    # Backward asof join picks most recent available rank at or before match date.
    matches = pd.merge_asof(
        matches.sort_values("date"),
        home_ranking.sort_values("date"),
        by="home_team",
        on="date",
        direction="backward"
    )

    # Repeat same logic for away side so both teams have ranking context.
    away_ranking = ranking.rename(columns={"team": "away_team", "rank": "away_rank", "total_points": "away_points"})
    matches = pd.merge_asof(
        matches.sort_values("date"),
        away_ranking.sort_values("date"),
        by="away_team",
        on="date",
        direction="backward"
    )

    # Fill missing ranks with median to keep rows trainable even when rank unavailable.
    matches["home_rank"] = matches["home_rank"].fillna(matches["home_rank"].median())
    matches["away_rank"] = matches["away_rank"].fillna(matches["away_rank"].median())

    # Relative strength feature; positive means home side has better rank (lower number).
    matches["rank_diff"] = matches["away_rank"] - matches["home_rank"]

    # Persist enriched dataset consumed directly by model training.
    matches.to_csv(OUTPUT_PATH, index=False)
    print(f"Merged dataset saved → {OUTPUT_PATH}")

if __name__ == "__main__":
    # Entrypoint guard for executable script style.
    merge_rankings()
