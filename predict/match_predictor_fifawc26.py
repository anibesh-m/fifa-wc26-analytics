import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

MODEL_PATH = "models/xgboost_model.pkl"
DATA_PATH = "data/matches_with_rank.csv"

def load_resources():
    df = pd.read_csv(DATA_PATH)
    
    # Load model
    model = joblib.load(MODEL_PATH)

    return df, model

def get_team_features(df, home_team, away_team):
    # Get latest available record for each team
    home = df[df['home_team'] == home_team].sort_values("date").tail(1)
    away = df[df['away_team'] == away_team].sort_values("date").tail(1)

    if home.empty or away.empty:
        raise ValueError("One of the teams doesn't exist in data.")

    home_form = float(home["home_form"].values[0])
    away_form = float(away["away_form"].values[0])
    rank_diff = float(home["rank_diff"].values[0])  # already home - away relation
    
    return {
        "home_form": home_form,
        "away_form": away_form,
        "neutral": 1,  # World Cup matches are neutral
        "rank_diff": rank_diff
    }

def predict(home_team, away_team):
    df, model = load_resources()
    features = get_team_features(df, home_team, away_team)

    X = pd.DataFrame([features])
    prob = model.predict_proba(X)[0]

    return {
        "home_team": home_team,
        "away_team": away_team,
        "home_win_prob": round(prob[1], 3),
        "away_win_prob": round(prob[0], 3),
        "draw_prob_placeholder": 0.20  # We will model draws separately later
    }

if __name__ == "__main__":
    print(predict("Brazil", "Germany"))
