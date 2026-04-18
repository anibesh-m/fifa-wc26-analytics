# World Cup Predictor

This repository contains a small end-to-end pipeline for cleaning football match data,
engineering features, training simple models, and running tournament simulations.

## Project Structure

```text
app/
└── streamlit_wc26.py                 # Streamlit app for interactive exploration
data/                                 # Raw and processed datasets
features/
└── feature_engg_fifawc26.py          # Feature engineering pipeline
models/                               # Trained model artifacts
notebooks/
└── eda_fifawc26.ipynb                # Exploratory analysis notebook
output/                               # Simulation outputs and reports
predict/                              # Match, group, and knockout simulators
training_model/
├── baseline_fifawc26.py
└── model_v2_fifawc26.py              # Main model training script
utils/                                # Preprocessing and ranking merge helpers
runner.py                             # CLI entry point to orchestrate pipeline
requirements.txt                      # Python dependencies
LICENSE                               # MIT license
```

## Files of Interest

- `data/` - raw and processed CSVs used by the pipeline
- `utils/preprocessing_fifawc26.py` - basic cleaning and feature scaffolding
- `features/feature_engg_fifawc26.py` - computes simple form features
- `utils/add_ranking_fifawc26.py` - merges FIFA ranking data into matches
- `training_model/model_v2_fifawc26.py` - trains models and saves to `models/`
- `predict/` - group and knockout simulators and match predictor
- `app/streamlit_wc26.py` - Streamlit app for interactive exploration
- `runner.py` - CLI runner to orchestrate the full flow

## Quickstart

1. (Optional) Activate the project's virtualenv if present:

```bash
source wc26/bin/activate
```

2. Install dependencies (if you don't have them already):

```bash
pip install -r requirements.txt
```

If there is no `requirements.txt`, the repo uses common packages like `pandas`,
`scikit-learn`, `xgboost`, `joblib`, and `streamlit`.

## Run the Pipeline

- Run the full pipeline (ETL -> features -> ranking merge -> train -> simulations):

```bash
python runner.py --all
```

- Run individual steps:

```bash
python runner.py --preprocess          # clean raw data -> data/matches_cleaned.csv
python runner.py --features            # compute features -> data/matches_features.csv
python runner.py --add-ranking         # merge rankings -> data/matches_with_rank.csv
python runner.py --train               # train models and save into models/
python runner.py --simulate-groups     # simulate group stage and write output/
python runner.py --simulate-knockout   # single-run knockout bracket
python runner.py --monte-carlo         # run monte carlo tournament simulations
```

- Predict a single match (requires trained model and merged data):

```bash
python runner.py --predict --home "Brazil" --away "Germany"
```

- Serve the Streamlit app:

```bash
python runner.py --serve
```

## Dry Run

Preview the commands without executing:

```bash
python runner.py --all --dry-run
```

## Notes
- `runner.py` launches existing scripts via the same Python executable to keep
  environments isolated. Ensure you run it with the intended Python (for
  example the `wc26` virtualenv included in the repo).
- If any step fails due to missing packages or files, check the terminal output
  for the failing command and install or prepare inputs as needed.

## License

MIT
