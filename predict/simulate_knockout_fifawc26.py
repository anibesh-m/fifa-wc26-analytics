import pandas as pd
import numpy as np
import itertools
import joblib
from pathlib import Path

DATA_PATH = Path("data/matches_with_rank.csv")
STANDINGS_PATH = Path("output/group_standings.csv")
MODEL_PATH = Path("models/xgboost_model.pkl")  # or randomforest_model.pkl

# --- Reuse core logic from group sim (you already have similar funcs) ---

def load_base_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    model = joblib.load(MODEL_PATH)
    return df, model

def build_team_stats(df):
    df = df.sort_values("date")
    team_stats = {}

    for _, row in df.iterrows():
        home = row["home_team"]
        away = row["away_team"]

        team_stats.setdefault(home, {})
        team_stats[home]["form"] = row.get("home_form", 0.5)
        team_stats[home]["rank"] = row.get("home_rank", np.nan)

        team_stats.setdefault(away, {})
        team_stats[away]["form"] = row.get("away_form", 0.5)
        team_stats[away]["rank"] = row.get("away_rank", np.nan)

    ranks = [v["rank"] for v in team_stats.values() if not pd.isna(v["rank"])]
    median_rank = np.median(ranks) if ranks else 100

    for t, v in team_stats.items():
        if pd.isna(v.get("rank", np.nan)):
            v["rank"] = median_rank

    return team_stats

def get_match_features(team_stats, home_team, away_team):
    DEFAULT_FORM = 0.5
    DEFAULT_RANK = 100

    def get_team(team_name):
        if team_name in team_stats:
            return team_stats[team_name]["form"], team_stats[team_name]["rank"]
        else:
            print(f"[WARN] No stats for {team_name}, using defaults")
            return DEFAULT_FORM, DEFAULT_RANK

    home_form, home_rank = get_team(home_team)
    away_form, away_rank = get_team(away_team)

    rank_diff = away_rank - home_rank  # same as training logic

    return {
        "home_form": home_form,
        "away_form": away_form,
        "neutral": 1,
        "rank_diff": rank_diff
    }

def predict_outcome_knockout(model, features, draw_rate=0.0, stochastic=True):
    """
    For knockouts, we cannot end in a draw.
    We still compute 3-way probs but force a winner.
    """
    X = pd.DataFrame([features])
    proba = model.predict_proba(X)[0]
    p_home_win_bin = proba[1]

    # approximate three-way
    base_draw = draw_rate
    non_draw_mass = 1.0 - base_draw
    p_home = p_home_win_bin * non_draw_mass
    p_away = (1.0 - p_home_win_bin) * non_draw_mass
    p_draw = base_draw

    # normalize
    total = p_home + p_away + p_draw
    p_home /= total
    p_away /= total
    p_draw /= total

    # if we decide to use no draws in knockouts: re-normalize without draw
    p_home_k = p_home / (p_home + p_away)
    p_away_k = p_away / (p_home + p_away)

    if not stochastic:
        winner = "home" if p_home_k >= p_away_k else "away"
    else:
        winner = np.random.choice(["home", "away"], p=[p_home_k, p_away_k])

    return winner, {
        "home_win_prob": p_home_k,
        "away_win_prob": p_away_k,
        "draw_prob_model": p_draw,
    }


# --- Bracket construction ---

def get_qualifiers_from_groups():
    standings = pd.read_csv(STANDINGS_PATH)

    # sort inside each group by points then wins (simple tie-breaker)
    standings = standings.sort_values(
        ["group", "points", "won"],
        ascending=[True, False, False]
    )

    qualifiers = {}
    third_places = []

    for group, g in standings.groupby("group"):
        g = g.reset_index(drop=True)

        # top 3 in each group
        top3 = g.head(3)
        first = top3.iloc[0]
        second = top3.iloc[1]
        third = top3.iloc[2]

        qualifiers[group] = {
            "1st": first["team"],
            "2nd": second["team"],
            "3rd": third["team"],
        }

        third_places.append({
            "group": group,
            "team": third["team"],
            "points": third["points"],
            "won": third["won"],
        })

    third_df = pd.DataFrame(third_places)
    # pick best 8 third-placed teams by points, then wins
    best_thirds = third_df.sort_values(
        ["points", "won"],
        ascending=[False, False]
    ).head(8).reset_index(drop=True)

    return qualifiers, best_thirds

def build_r32_matches(qualifiers, best_thirds):
    """
    Build Round of 32 fixtures from:
    - 12 group winners
    - 12 group runners-up
    - 8 best third-placed teams
    """
    groups = sorted(qualifiers.keys())

    winners = [qualifiers[g]["1st"] for g in groups]      # 12
    runners = [qualifiers[g]["2nd"] for g in groups]      # 12
    third_teams = best_thirds["team"].tolist()            # 8

    all_teams = winners + runners + third_teams           # 32 total

    fixtures = []
    for i in range(0, len(all_teams), 2):
        fixtures.append({
            "round": "R32",
            "home_team": all_teams[i],
            "away_team": all_teams[i+1],
        })

    return fixtures

def build_r16_matches(qualifiers):
    groups = sorted(qualifiers.keys())
    if len(groups) % 2 != 0:
        print("[WARN] Odd number of groups: last group will be ignored in bracket pairing")
        groups = groups[:-1]

    fixtures = []

    # pair groups: (A,B), (C,D), ...
    for i in range(0, len(groups), 2):
        g1, g2 = groups[i], groups[i+1]
        g1_w, g1_r = qualifiers[g1]["1st"], qualifiers[g1]["2nd"]
        g2_w, g2_r = qualifiers[g2]["1st"], qualifiers[g2]["2nd"]

        # matchups: g1_w vs g2_r and g2_w vs g1_r
        fixtures.append({
            "round": "R16",
            "home_team": g1_w,
            "away_team": g2_r,
            "pair": f"{g1}1-{g2}2"
        })
        fixtures.append({
            "round": "R16",
            "home_team": g2_w,
            "away_team": g1_r,
            "pair": f"{g2}1-{g1}2"
        })

    return fixtures


def play_round(teams_stats, model, matches, round_name, draw_rate=0.0, stochastic=True):
    next_round_teams = []
    results = []

    for m in matches:
        home = m["home_team"]
        away = m["away_team"]

        feats = get_match_features(teams_stats, home, away)
        winner_side, probs = predict_outcome_knockout(model, feats, draw_rate, stochastic)

        winner = home if winner_side == "home" else away

        results.append({
            "round": round_name,
            "home_team": home,
            "away_team": away,
            "winner": winner,
            "home_win_prob": probs["home_win_prob"],
            "away_win_prob": probs["away_win_prob"],
        })

        next_round_teams.append(winner)

    return next_round_teams, pd.DataFrame(results)


def build_next_round_matches(teams, round_name):
    """
    Given a list of winners in order, pair them sequentially.
    """
    fixtures = []
    for i in range(0, len(teams), 2):
        fixtures.append({
            "round": round_name,
            "home_team": teams[i],
            "away_team": teams[i+1],
        })
    return fixtures


def simulate_full_knockout(teams_stats, model, draw_rate_knockout=0.0, stochastic=True):
    # unpack both outputs: dict of qualifiers, df of best 3rd-placed teams
    qualifiers, best_thirds = get_qualifiers_from_groups()

    # build Round of 32 from:
    # - 12 group winners
    # - 12 group runners-up
    # - 8 best 3rd-placed teams
    r32_matches = build_r32_matches(qualifiers, best_thirds)

    if len(r32_matches) == 0:
        raise ValueError("No R32 matches built. Check group standings / qualifiers.")

    all_results = []
    current_matches = r32_matches

    # sequence of round labels; we’ll just reuse names as we go deeper
    round_labels = ["R32", "R16", "QF", "SF", "Final"]
    round_idx = 0

    while True:
        round_name = round_labels[min(round_idx, len(round_labels) - 1)]

        winners, res_df = play_round(
            teams_stats,
            model,
            current_matches,
            round_name,
            draw_rate_knockout,
            stochastic,
        )
        all_results.append(res_df)

        # if only 1 team left → champion found
        if len(winners) == 1:
            winner = winners[0]
            all_results_df = pd.concat(all_results, ignore_index=True)
            return winner, all_results_df

        # build next round
        next_round_name = round_labels[min(round_idx + 1, len(round_labels) - 1)]
        current_matches = build_next_round_matches(winners, next_round_name)
        round_idx += 1

def build_next_round_matches(teams, round_name):
    fixtures = []
    # pair sequentially; if odd length, last team is ignored (shouldn’t happen for 2^n)
    for i in range(0, len(teams) - 1, 2):
        fixtures.append({
            "round": round_name,
            "home_team": teams[i],
            "away_team": teams[i+1],
        })
    return fixtures

def main():
    print("Loading data + model...")
    df, model = load_base_data()
    team_stats = build_team_stats(df)

    # You can estimate draw rate from history if you want, but for knockouts we set ~0
    draw_rate_knockout = 0.0

    winner, results_df = simulate_full_knockout(team_stats, model, draw_rate_knockout, stochastic=False)

    print("\nSingle simulation knockout bracket:")
    print(results_df)
    print(f"\n🏆 Predicted champion (single run): {winner}")

    Path("output").mkdir(parents=True, exist_ok=True)
    results_df.to_csv("output/knockout_single_run.csv", index=False)
    print("Saved knockout_single_run.csv")


if __name__ == "__main__":
    main()
