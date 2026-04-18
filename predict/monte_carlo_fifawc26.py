import pandas as pd
from collections import Counter
from pathlib import Path
import argparse

# Import from your knockout simulator (same folder)
from simulate_knockout_fifawc26 import (
    load_base_data,
    build_team_stats,
    simulate_full_knockout,
)

# Number of tournament runs (default)
DEFAULT_N_SIM = 1000  # you can bump this to 5000 later if it's fast


def main(n_sim: int = DEFAULT_N_SIM):
    print("Loading data + model...")
    df, model = load_base_data()
    team_stats = build_team_stats(df)

    winners = []

    for i in range(n_sim):
        winner, _ = simulate_full_knockout(
            team_stats,
            model,
            draw_rate_knockout=0.0,  # small draw mass, but we force a winner anyway
            stochastic=True,          # VERY IMPORTANT: randomness ON
        )
        winners.append(winner)

        if (i + 1) % 50 == 0:
            print(f"Simulations completed: {i + 1}/{n_sim}")

    counts = Counter(winners)
    total = float(n_sim)

    summary = pd.DataFrame(
        [
            {"team": team, "wins": cnt, "win_prob": cnt / total}
            for team, cnt in counts.items()
        ]
    ).sort_values("win_prob", ascending=False)

    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "monte_carlo_winners_48teams.csv"

    summary.to_csv(out_path, index=False)

    print("\n🏆 Monte Carlo World Cup 2026 – Win Probabilities (Top 10):")
    print(summary.head(10))
    print(f"\nFull results saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Monte Carlo tournament simulations")
    parser.add_argument("--n-sim", type=int, default=DEFAULT_N_SIM, help="Number of tournament simulations to run")
    args = parser.parse_args()
    main(n_sim=args.n_sim)
