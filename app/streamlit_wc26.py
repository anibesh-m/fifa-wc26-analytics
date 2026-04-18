import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import itertools
import json

# --------- Paths ---------
DATA_PATH = Path("data/matches_with_rank.csv")
GROUPS_PATH = Path("data/groups.csv")
MODEL_PATH = Path("models/xgboost_model.pkl")    # or randomforest_model.pkl if you're using RF
MC_WINNERS_PATH = Path("output/monte_carlo_winners_48teams.csv")
STANDINGS_PATH = Path("output/group_standings.csv")


# --------- Core helpers (existing) ---------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    return model


@st.cache_data
def build_team_stats(df: pd.DataFrame):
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
    median_rank = float(np.median(ranks)) if ranks else 100.0

    for t, v in team_stats.items():
        if pd.isna(v.get("rank", np.nan)):
            v["rank"] = median_rank

    return team_stats


def get_match_features(team_stats, home_team, away_team):
    DEFAULT_FORM = 0.5
    DEFAULT_RANK = 100.0

    def get_team(name):
        if name in team_stats:
            return team_stats[name]["form"], team_stats[name]["rank"]
        else:
            return DEFAULT_FORM, DEFAULT_RANK

    home_form, home_rank = get_team(home_team)
    away_form, away_rank = get_team(away_team)

    rank_diff = away_rank - home_rank   # must match training logic

    return pd.DataFrame([{
        "home_form": home_form,
        "away_form": away_form,
        "neutral": 1,
        "rank_diff": rank_diff
    }])


def predict_match(model, features, global_draw_rate=0.25):
    proba = model.predict_proba(features)[0]
    # proba[1] = P(home wins in binary model)
    p_home_bin = float(proba[1])

    non_draw_mass = 1.0 - global_draw_rate
    p_home = p_home_bin * non_draw_mass
    p_away = (1.0 - p_home_bin) * non_draw_mass
    p_draw = global_draw_rate

    total = p_home + p_away + p_draw
    p_home /= total
    p_away /= total
    p_draw /= total

    return {
        "home": p_home,
        "draw": p_draw,
        "away": p_away,
    }


@st.cache_data
def load_mc_winners():
    if not MC_WINNERS_PATH.exists():
        return None
    df = pd.read_csv(MC_WINNERS_PATH)
    df = df.sort_values("win_prob", ascending=False).reset_index(drop=True)
    return df


@st.cache_data
def load_group_teams():
    if not GROUPS_PATH.exists():
        return []
    df = pd.read_csv(GROUPS_PATH)
    teams = sorted(df["team"].unique().tolist())
    return teams


@st.cache_data
def load_group_standings_file():
    if not STANDINGS_PATH.exists():
        return None
    df = pd.read_csv(STANDINGS_PATH)
    return df


# --------- New: Group simulation + knockout helpers for 48-team WC ---------

def simulate_groups_once(df, model, team_stats, groups_df, stochastic=True):
    """
    Simulate full group stage once (round-robin inside each group).
    Returns:
      - standings_df: points table for all groups
      - match_results_df: each group match result
    """
    # estimate draw rate from historical data
    if "result" in df.columns:
        draw_rate = float((df["result"] == "draw").mean())
    else:
        draw_rate = 0.25

    all_tables = []
    all_results = []

    for group_name, g in groups_df.groupby("group"):
        teams = g["team"].tolist()

        # init standings
        table = {
            t: {"group": group_name, "team": t, "points": 0, "played": 0, "won": 0, "drawn": 0, "lost": 0}
            for t in teams
        }

        fixtures = list(itertools.combinations(teams, 2))

        for home, away in fixtures:
            probs = symmetric_match_probs(team_stats, model, home, away, draw_rate=draw_rate)
            p_home = probs["a_win"]
            p_away = probs["b_win"]
            p_draw = probs["draw"]

            if stochastic:
                outcome = np.random.choice(
                    ["home_win", "draw", "away_win"],
                    p=[p_home, p_draw, p_away]
                )
            else:
                # deterministic: pick max probability
                tmp = {"home_win": p_home, "draw": p_draw, "away_win": p_away}
                outcome = max(tmp, key=tmp.get)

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
            else:
                table[home]["points"] += 1
                table[away]["points"] += 1
                table[home]["drawn"] += 1
                table[away]["drawn"] += 1

            all_results.append({
                "stage": "Group",
                "group": group_name,
                "home_team": home,
                "away_team": away,
                "outcome": outcome,
                "home_win_prob": p_home,
                "draw_prob": p_draw,
                "away_win_prob": p_away,
            })

        group_table = pd.DataFrame(table.values())
        group_table = group_table.sort_values(["group", "points", "won"], ascending=[True, False, False])
        all_tables.append(group_table)

    standings_df = pd.concat(all_tables, ignore_index=True)
    match_results_df = pd.DataFrame(all_results)
    return standings_df, match_results_df


def get_qualifiers_48(standings_df):
    """
    12 groups of 4 -> 48 teams.
    Qualify:
      - top 2 in each group (12 * 2 = 24)
      - best 8 third-placed teams = 8
      -> 32 teams for R32
    """
    standings_df = standings_df.sort_values(["group", "points", "won"], ascending=[True, False, False])

    qualifiers = {}
    third_places = []

    for group_name, g in standings_df.groupby("group"):
        g = g.reset_index(drop=True)
        top3 = g.head(3)

        first = top3.iloc[0]
        second = top3.iloc[1]
        third = top3.iloc[2]

        qualifiers[group_name] = {
            "1st": first["team"],
            "2nd": second["team"],
            "3rd": third["team"],
        }

        third_places.append({
            "group": group_name,
            "team": third["team"],
            "points": third["points"],
            "won": third["won"],
        })

    third_df = pd.DataFrame(third_places)
    best_thirds = third_df.sort_values(["points", "won"], ascending=[False, False]).head(8).reset_index(drop=True)
    return qualifiers, best_thirds


def build_r32_matches(qualifiers, best_thirds):
    groups = sorted(qualifiers.keys())

    winners = [qualifiers[g]["1st"] for g in groups]      # 12
    runners = [qualifiers[g]["2nd"] for g in groups]      # 12
    third_teams = best_thirds["team"].tolist()            # 8

    all_teams = winners + runners + third_teams           # 32

    fixtures = []
    for i in range(0, len(all_teams), 2):
        fixtures.append({
            "round": "R32",
            "home_team": all_teams[i],
            "away_team": all_teams[i + 1],
        })
    return fixtures


def predict_outcome_knockout(model, team_stats, home, away, draw_rate_knockout=0.0, stochastic=True):
    # start from symmetric neutral probabilities
    probs_sym = symmetric_match_probs(team_stats, model, home, away, draw_rate=draw_rate_knockout)

    p_home_raw = probs_sym["a_win"]  # home == team_a
    p_away_raw = probs_sym["b_win"]

    # ignore draw in knockouts (decided on pens etc.)
    denom = p_home_raw + p_away_raw
    if denom == 0:
        p_home_k = 0.5
        p_away_k = 0.5
    else:
        p_home_k = p_home_raw / denom
        p_away_k = p_away_raw / denom

    if stochastic:
        winner_side = np.random.choice(["home", "away"], p=[p_home_k, p_away_k])
    else:
        winner_side = "home" if p_home_k >= p_away_k else "away"

    winner = home if winner_side == "home" else away

    return winner, {
        "home_win_prob": p_home_k,
        "away_win_prob": p_away_k,
        "draw_prob_model": probs_sym["draw"],
    }



def build_next_round_matches(teams, round_name):
    fixtures = []
    for i in range(0, len(teams) - 1, 2):
        fixtures.append({
            "round": round_name,
            "home_team": teams[i],
            "away_team": teams[i + 1],
        })
    return fixtures

def symmetric_match_probs(team_stats, model, team_a, team_b, draw_rate=0.25):
    # A as home, B as away
    feats_ab = get_match_features(team_stats, team_a, team_b)
    p_home_ab = float(model.predict_proba(feats_ab)[0][1])  # P(A wins)

    # B as home, A as away
    feats_ba = get_match_features(team_stats, team_b, team_a)
    p_home_ba = float(model.predict_proba(feats_ba)[0][1])  # P(B wins)

    score_a = 0.5 * (p_home_ab + (1.0 - p_home_ba))
    score_b = 1.0 - score_a

    non_draw_mass = 1.0 - draw_rate
    p_a = score_a * non_draw_mass
    p_b = score_b * non_draw_mass
    p_d = draw_rate

    total = p_a + p_b + p_d
    p_a /= total
    p_b /= total
    p_d /= total

    return {
        "a_win": p_a,
        "draw": p_d,
        "b_win": p_b,
    }


def simulate_knockout_48(team_stats, model, standings_df, draw_rate_knockout=0.05, stochastic=True):
    qualifiers, best_thirds = get_qualifiers_48(standings_df)
    r32_matches = build_r32_matches(qualifiers, best_thirds)

    all_results = []
    current_matches = r32_matches
    round_labels = ["R32", "R16", "QF", "SF", "Final"]
    round_idx = 0

    while True:
        round_name = round_labels[min(round_idx, len(round_labels) - 1)]
        winners = []
        round_rows = []

        for m in current_matches:
            home = m["home_team"]
            away = m["away_team"]
            winner, probs = predict_outcome_knockout(
                model, team_stats, home, away,
                draw_rate_knockout=draw_rate_knockout,
                stochastic=stochastic
            )
            winners.append(winner)
            round_rows.append({
                "stage": "Knockout",
                "round": round_name,
                "home_team": home,
                "away_team": away,
                "winner": winner,
                "home_win_prob": probs["home_win_prob"],
                "away_win_prob": probs["away_win_prob"],
            })

        round_df = pd.DataFrame(round_rows)
        all_results.append(round_df)

        if len(winners) == 1:
            champion = winners[0]
            all_knockout_df = pd.concat(all_results, ignore_index=True)
            return champion, all_knockout_df

        # next round
        next_round_name = round_labels[min(round_idx + 1, len(round_labels) - 1)]
        current_matches = build_next_round_matches(winners, next_round_name)
        round_idx += 1


# --------- Streamlit UI ---------

def main():
    st.set_page_config(page_title="World Cup 2026 Predictor", layout="wide")
    st.title("🏆 World Cup 2026 Predictor (WC26)")

    df = load_data()
    model = load_model()
    team_stats = build_team_stats(df)
    teams_from_groups = load_group_teams()
    all_known_teams = sorted(set(list(team_stats.keys()) + teams_from_groups))

    tab1, tab2, tab3 = st.tabs([
        "⚔️ Match Predictor",
        "📊 Tournament Winner Probabilities",
        "📋 Groups & Tournament Simulation"
    ])

    # ---- Tab 1: Match predictor ----
    with tab1:
        st.subheader("Single Match Prediction")

        col1, col2 = st.columns(2)
        with col1:
            home_team = st.selectbox("Home team (for model perspective)", all_known_teams, index=0)
        with col2:
            away_team = st.selectbox("Away team", all_known_teams, index=1)

        if st.button("Predict match outcome"):
            if home_team == away_team:
                st.warning("Please select two different teams.")
            else:
                if "result" in df.columns:
                    draw_rate = float((df["result"] == "draw").mean())
                else:
                    draw_rate = 0.25

                probs = symmetric_match_probs(team_stats, model, home_team, away_team, draw_rate=draw_rate)

                st.metric(f"{home_team} win", f"{probs['a_win']*100:.1f}%")
                st.metric("Draw", f"{probs['draw']*100:.1f}%")
                st.metric(f"{away_team} win", f"{probs['b_win']*100:.1f}%")



    # ---- Tab 2: Monte Carlo winners ----
    with tab2:
        st.subheader("World Cup 2026 – Title Odds (Monte Carlo)")

        mc_df = load_mc_winners()
        if mc_df is None:
            st.info("Monte Carlo file not found. Run your monte_carlo_fifawc26.py script first.")
        else:
            st.write("Top teams by simulated win probability:")
            st.dataframe(
                mc_df.assign(win_prob_pct=lambda d: (d["win_prob"] * 100).round(2))[
                    ["team", "wins", "win_prob_pct"]
                ].rename(columns={"win_prob_pct": "win_prob_%"}),
                use_container_width=True
            )

            st.bar_chart(
                mc_df.head(10).set_index("team")["win_prob"]
            )

    # ---- Tab 3: Groups & Tournament Simulation ----
    with tab3:
        st.subheader("Group Standings & Full Tournament Simulation")

        standings_file_df = load_group_standings_file()
        groups_df = pd.read_csv(GROUPS_PATH) if GROUPS_PATH.exists() else None

        # 1) Visualize existing group standings from CSV (last offline run)
        st.markdown("### Existing Group Standings (from group_standings.csv)")
        if standings_file_df is None:
            st.info("No group_standings.csv found yet. Run your group simulation script first.")
        else:
            group_names = sorted(standings_file_df["group"].unique().tolist())
            selected_group = st.selectbox("Select group", group_names)
            gtable = standings_file_df[standings_file_df["group"] == selected_group].copy()
            gtable = gtable.sort_values(["points", "won"], ascending=[False, False])
            st.dataframe(gtable, use_container_width=True)

        st.markdown("---")
        st.markdown("### Re-simulate Full Tournament (Groups + Knockouts)")

        if groups_df is None:
            st.warning("No data/groups.csv found. Add groups before simulating.")
        else:
            if st.button("Simulate new full tournament run"):
                with st.spinner("Simulating group stage and knockouts..."):
                    # simulate groups in-memory
                    sim_standings, sim_group_matches = simulate_groups_once(
                        df, model, team_stats, groups_df, stochastic=True
                    )

                    # simulate knockout from these standings
                    champion, sim_knockout_matches = simulate_knockout_48(
                        team_stats, model, sim_standings,
                        draw_rate_knockout=0.05,
                        stochastic=True
                    )

                    st.success(f"🏆 Champion of this simulation: **{champion}**")

                    st.markdown("#### Simulated Group Standings (all groups)")
                    st.dataframe(
                        sim_standings.sort_values(["group", "points", "won"], ascending=[True, False, False]),
                        use_container_width=True
                    )

                    st.markdown("#### Simulated Knockout Bracket Matches")
                    st.dataframe(
                        sim_knockout_matches,
                        use_container_width=True
                    )

                    # Combine everything for export
                    sim_full = pd.concat([sim_group_matches, sim_knockout_matches], ignore_index=True)

                    csv_bytes = sim_full.to_csv(index=False).encode("utf-8")
                    json_str = sim_full.to_json(orient="records")
                    json_bytes = json_str.encode("utf-8")

                    st.markdown("#### Download this simulation")

                    st.download_button(
                        "⬇️ Download simulation as CSV",
                        data=csv_bytes,
                        file_name="wc26_simulation_run.csv",
                        mime="text/csv",
                    )

                    st.download_button(
                        "⬇️ Download simulation as JSON",
                        data=json_bytes,
                        file_name="wc26_simulation_run.json",
                        mime="application/json",
                    )


if __name__ == "__main__":
    main()
