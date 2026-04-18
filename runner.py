#!/usr/bin/env python3
"""
runner.py

Orchestrates the main ETL / training / simulation / prediction flow for the
project. Provides a small CLI to run individual steps or the entire pipeline.

Usage examples:
  python runner.py --all
  python runner.py --preprocess
  python runner.py --train
  python runner.py --simulate-groups
  python runner.py --predict --home "Brazil" --away "Germany"

This runner uses the same Python executable as the one that runs this script
and invokes the project scripts as subprocesses for isolation.
"""
import argparse
import subprocess
import sys
from pathlib import Path
import importlib
import json
import pandas as pd
import difflib

ROOT = Path(__file__).parent.resolve()


def run_script(script_path, extra_args=None, dry_run=False):
    extra_args = extra_args or []
    cmd = [sys.executable, str(script_path)] + extra_args
    print(f"> Running: {' '.join(cmd)} (cwd={ROOT})")
    if dry_run:
        return 0
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        return 0
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Script failed: {e}")
        return e.returncode


def step_pull_data(args):
    return run_script(Path("data/pull_data_fifawc26.py"), dry_run=args.dry_run)


def step_pull_ranking(args):
    return run_script(Path("data/pull_ranking_data_fifawc26.py"), dry_run=args.dry_run)


def step_preprocess(args):
    return run_script(Path("utils/preprocessing_fifawc26.py"), dry_run=args.dry_run)


def step_preprocess_ranking(args):
    return run_script(Path("utils/preprocessing_ranking_fifawc26.py"), dry_run=args.dry_run)


def step_feature_eng(args):
    return run_script(Path("features/feature_engg_fifawc26.py"), dry_run=args.dry_run)


def step_add_ranking(args):
    return run_script(Path("utils/add_ranking_fifawc26.py"), dry_run=args.dry_run)


def step_train(args):
    # Ensure models dir exists
    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    return run_script(Path("training_model/model_v2_fifawc26.py"), dry_run=args.dry_run)


def step_simulate_groups(args):
    return run_script(Path("predict/simulate_groups_fifawc26.py"), dry_run=args.dry_run)


def step_simulate_knockout(args):
    return run_script(Path("predict/simulate_knockout_fifawc26.py"), dry_run=args.dry_run)


def step_monte_carlo(args):
    # Pass configured number of simulations to the monte carlo script
    extra = []
    if getattr(args, "n_sim", None) is not None:
        extra = ["--n-sim", str(args.n_sim)]
    return run_script(Path("predict/monte_carlo_fifawc26.py"), extra_args=extra, dry_run=args.dry_run)


def step_normalize_groups(args):
    """Normalize team names in `data/groups.csv` to match `data/matches_with_rank.csv`.
    Uses `data/former_names.csv` and a small alias table, plus fuzzy matching.
    """
    groups_path = ROOT / "data" / "groups.csv"
    matches_path = ROOT / "data" / "matches_with_rank.csv"
    former_path = ROOT / "data" / "former_names.csv"

    if not groups_path.exists():
        print(f"[WARN] groups file not found: {groups_path}")
        return 0
    if not matches_path.exists():
        print(f"[WARN] matches file not found: {matches_path} — run add-ranking first")
        return 0

    known = set()
    try:
        dfm = pd.read_csv(matches_path)
        known.update(dfm["home_team"].dropna().unique().tolist())
        known.update(dfm["away_team"].dropna().unique().tolist())
    except Exception as e:
        print(f"[ERROR] reading matches: {e}")
        return 1

    # former names mapping
    former_map = {}
    if former_path.exists():
        try:
            fdf = pd.read_csv(former_path)
            for _, r in fdf.iterrows():
                former_map[str(r.get("former", ""))] = str(r.get("current", ""))
        except Exception:
            pass

    # load optional team aliases CSV (alias,canonical)
    aliases_path = ROOT / "data" / "team_aliases.csv"
    manual_aliases = {}
    if aliases_path.exists():
        try:
            adf = pd.read_csv(aliases_path)
            for _, r in adf.iterrows():
                a = str(r.get("alias", "")).strip()
                c = str(r.get("canonical", "")).strip()
                if a and c:
                    manual_aliases[a] = c
        except Exception:
            # fall back to small hardcoded map
            manual_aliases = {
                "USA": "United States",
                "Korea Republic": "South Korea",
                "Republic of Ireland": "Republic of Ireland",
                "Czechia": "Czech Republic",
            }
    else:
        manual_aliases = {
            "USA": "United States",
            "Korea Republic": "South Korea",
            "Republic of Ireland": "Republic of Ireland",
            "Czechia": "Czech Republic",
        }

    # read groups
    gdf = pd.read_csv(groups_path)
    changed = []

    for i, row in gdf.iterrows():
        team = str(row["team"]).strip()
        if team in known:
            continue

        mapped = None
        # former names
        if team in former_map and former_map[team] in known:
            mapped = former_map[team]

        # manual aliases
        if mapped is None and team in manual_aliases and manual_aliases[team] in known:
            mapped = manual_aliases[team]

        # case-insensitive exact
        if mapped is None:
            for k in known:
                if k.lower() == team.lower():
                    mapped = k
                    break

        # fuzzy match
        if mapped is None:
            choices = difflib.get_close_matches(team, list(known), n=1, cutoff=0.8)
            if choices:
                mapped = choices[0]

        if mapped is not None and mapped != team:
            changed.append((team, mapped))
            gdf.at[i, "team"] = mapped

    if changed:
        gdf.to_csv(groups_path, index=False)
        print("Normalized groups.csv entries:")
        for a, b in changed:
            print(f" - {a} -> {b}")
    else:
        print("No changes needed for groups.csv")

    return 0


def step_predict(args):
    # Import the predictor and call its predict function directly so we can
    # pass team names and get structured output.
    mod_name = "predict.match_predictor_fifawc26"
    try:
        spec = importlib.import_module(mod_name)
    except Exception as e:
        print(f"[ERROR] Could not import predictor module {mod_name}: {e}")
        return 2

    if not hasattr(spec, "predict"):
        print(f"[ERROR] module {mod_name} has no 'predict(home, away)' function")
        return 2

    if not args.home or not args.away:
        print("[ERROR] --home and --away are required for --predict")
        return 2

    try:
        out = spec.predict(args.home, args.away)
        print(json.dumps(out, indent=2))
        return 0
    except Exception as e:
        print(f"[ERROR] Prediction failed: {e}")
        return 3


def step_serve(args):
    # Start the streamlit app
    cmd = [sys.executable, "-m", "streamlit", "run", "app/streamlit_wc26.py"]
    print(f"> Running: {' '.join(cmd)} (cwd={ROOT})")
    if args.dry_run:
        return 0
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        return 0
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Streamlit failed: {e}")
        return e.returncode


def run_all(args):
    steps = [
        step_pull_data,
        step_pull_ranking,
        step_preprocess,
        step_preprocess_ranking,
        step_feature_eng,
        step_normalize_groups,
        step_add_ranking,
        step_train,
        step_simulate_groups,
        step_simulate_knockout,
        step_monte_carlo,
    ]

    for fn in steps:
        print(f"\n--- STEP: {fn.__name__} ---")
        code = fn(args)
        if code != 0:
            print(f"[ERROR] Step {fn.__name__} failed with code {code}. Aborting.")
            return code
    print("\nAll steps completed successfully.")
    return 0


def make_parser():
    p = argparse.ArgumentParser(description="Run the project pipeline (ETL, train, simulate, predict)")
    p.add_argument("--all", action="store_true", help="Run full pipeline in order")
    p.add_argument("--pull-data", action="store_true")
    p.add_argument("--pull-ranking", action="store_true")
    p.add_argument("--preprocess", action="store_true")
    p.add_argument("--preprocess-ranking", action="store_true")
    p.add_argument("--features", action="store_true")
    p.add_argument("--add-ranking", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--simulate-groups", action="store_true")
    p.add_argument("--simulate-knockout", action="store_true")
    p.add_argument("--monte-carlo", action="store_true")
    p.add_argument("--n-sim", type=int, default=1000, help="Number of Monte Carlo simulations (used with --monte-carlo or --all)")
    p.add_argument("--normalize-groups", action="store_true", help="Normalize team names in data/groups.csv before simulations")
    p.add_argument("--predict", action="store_true")
    p.add_argument("--serve", action="store_true", help="Serve the Streamlit app")
    p.add_argument("--home", type=str, help="Home team name for --predict")
    p.add_argument("--away", type=str, help="Away team name for --predict")
    p.add_argument("--dry-run", action="store_true", help="Show commands without executing")
    return p


def main():
    parser = make_parser()
    args = parser.parse_args()

    # If --all provided, run everything
    if args.all:
        return_code = run_all(args)
        sys.exit(return_code)

    # Map flags to functions
    mapping = [
        (args.pull_data, step_pull_data),
        (args.pull_ranking, step_pull_ranking),
        (args.preprocess, step_preprocess),
        (args.preprocess_ranking, step_preprocess_ranking),
        (args.features, step_feature_eng),
        (args.normalize_groups, step_normalize_groups),
        (args.add_ranking, step_add_ranking),
        (args.train, step_train),
        (args.simulate_groups, step_simulate_groups),
        (args.simulate_knockout, step_simulate_knockout),
        (args.monte_carlo, step_monte_carlo),
        (args.predict, step_predict),
        (args.serve, step_serve),
    ]

    any_run = False
    for flag, fn in mapping:
        if flag:
            any_run = True
            code = fn(args)
            if code != 0:
                print(f"[ERROR] Step {fn.__name__} failed (exit {code}).")
                sys.exit(code)

    if not any_run:
        print("No action requested. Use --help to see options. Example: python runner.py --all")


if __name__ == "__main__":
    main()
