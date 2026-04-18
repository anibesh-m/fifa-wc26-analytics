import pandas as pd
import numpy as np
import itertools
import joblib
from pathlib import Path

DATA_PATH = Path("data/matches_with_rank.csv")
GROUPS_PATH = Path("data/groups.csv")
MODEL_PATH = Path("models/xgboost_model.pkl")  # or randomforest_model.pkl if you saved RF


def load_base_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    model = joblib.load(MODEL_PATH)
    return df, model


def build_team_stats(df):
    """
    Build a dict with latest form + rank for each team.
    """
    df = df.sort_values("date")

    team_stats = {}

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]

        # update home
        team_stats.setdefault(home, {})
        team_stats[home]["form"] = row.get("home_form", 0.5)
        team_stats[home]["rank"] = row.get("home_rank", np.nan)

        # update away
        team_stats.setdefault(away, {})
        team_stats[away]["form"] = row.get("away_form", 0.5)
        team_stats[away]["rank"] = row.get("away_rank", np.nan)

    # fill missing ranks with median
    ranks = [v["rank"] for v in team_stats.values() if not pd.isna(v["rank"])]
    median_rank = np.median(ranks) if ranks else 100

    for t, v in team_stats.items():
        if pd.isna(v.get("rank", np.nan)):
            v["rank"] = median_rank

    return team_stats


def get_match_features(team_stats, home_team, away_team):
    if home_team not in team_stats or away_team not in team_stats:
        raise ValueError(f"Missing stats for {home_team} or {away_team}")

    home_form = team_stats[home_team]["form"]
    away_form = team_stats[away_team]["form"]
    home_rank = team_stats[home_team]["rank"]
    away_rank = team_stats[away_team]["rank"]

    rank_diff = away_rank - home_rank  # must match how you trained "rank_diff"

    return {
        "home_form": home_form,
        "away_form": away_form,
        "neutral": 1,          # World Cup matches are neutral
        "rank_diff": rank_diff
    }


def predict_outcome(model, features, global_draw_rate=0.25, stochastic=True):
    """
    Use binary home_win model to approximate win/draw/loss.
    """
    X = pd.DataFrame([features])
    proba = model.predict_proba(X)[0]

    # classes_ is [0, 1] => [no home win, home win]
    p_home_win = proba[1]
    p_no_home = proba[0]

    # Inject draws using global draw rate
    # Keep home vs away ratio from the model
    non_draw_mass = 1.0 - global_draw_rate
    p_home = p_home_win * non_draw_mass
    p_away = (1.0 - p_home_win) * non_draw_mass
    p_draw = global_draw_rate

    # Normalize just in case
    total = p_home + p_away + p_draw
    p_home /= total
    p_away /= total
    p_draw /= total

    if not stochastic:
        # Deterministic: choose max prob
        probs = {"home_win": p_home, "draw": p_draw, "away_win": p_away}
        return max(probs, key=probs.get), probs

    outcome = np.random.choice(
        ["home_win", "draw", "away_win"],
        p=[p_home, p_draw, p_away]
    )
    return outcome, {"home_win": p_home, "draw": p_draw, "away_win": p_away}


def simulate_group(group_name, teams, team_stats, model, global_draw_rate):
    # standings: dict per team
    table = {
        team: {"team": team, "points": 0, "played": 0, "won": 0, "drawn": 0, "lost": 0}
        for team in teams
    }

    fixtures = list(itertools.combinations(teams, 2))  # every pair once

    results = []

    for home, away in fixtures:
        feats = get_match_features(team_stats, home, away)
        outcome, probs = predict_outcome(model, feats, global_draw_rate)

        table[home]["played"] += 1
        table[away]["played"] += 1

        if outcome == "home_win":
            table[home]["points"] += 3
            table[home]["won"] += 1
            table[away]["lost"] += 1
        elif outcome == "away_win":
            table[away]["points"] += 3
            table[away]["won"] += 1
            table[home]["lost"] += 1
        else:  # draw
            table[home]["points"] += 1
            table[away]["points"] += 1
            table[home]["drawn"] += 1
            table[away]["drawn"] += 1

        results.append({
            "group": group_name,
            "home_team": home,
            "away_team": away,
            "outcome": outcome,
            "home_win_prob": probs["home_win"],
            "draw_prob": probs["draw"],
            "away_win_prob": probs["away_win"]
        })

    table_df = pd.DataFrame(table.values())
    table_df["group"] = group_name
    table_df = table_df.sort_values(["points", "won"], ascending=[False, False]).reset_index(drop=True)

    results_df = pd.DataFrame(results)
    return table_df, results_df


def main():
    print("Loading data and model...")
    df, model = load_base_data()
    team_stats = build_team_stats(df)

    # Use actual draw rate from historical data
    if "result" in df.columns:
        draw_rate = (df["result"] == "draw").mean()
    else:
        draw_rate = 0.25

    groups_df = pd.read_csv(GROUPS_PATH)
    all_tables = []
    all_results = []

    for group_name, g in groups_df.groupby("group"):
        teams = g["team"].tolist()
        print(f"\nSimulating group {group_name} with teams: {teams}")
        table_df, results_df = simulate_group(group_name, teams, team_stats, model, draw_rate)
        all_tables.append(table_df)
        all_results.append(results_df)

        print("\nStandings:")
        print(table_df[["group", "team", "points", "won", "drawn", "lost"]])

    final_table = pd.concat(all_tables, ignore_index=True)
    final_results = pd.concat(all_results, ignore_index=True)

    Path("output").mkdir(parents=True, exist_ok=True)
    final_table.to_csv("output/group_standings.csv", index=False)
    final_results.to_csv("output/group_match_results.csv", index=False)

    print("\nSaved:")
    print(" - output/group_standings.csv")
    print(" - output/group_match_results.csv")


if __name__ == "__main__":
    main()
