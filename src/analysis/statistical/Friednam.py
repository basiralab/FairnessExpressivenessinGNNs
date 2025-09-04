"""
Friedman.py
Performs the Friedman statistical tests on observations.
"""

import argparse, os, sys
from pathlib import Path
import pandas as pd
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from observations.GenerateObservations import generate_synthetic_fairness_data

DATASETS = ["AMES", "ESOL", "Lipophilicity", "QM9", "ZINC250k"]

def dataset_to_filename(dataset):
    stem = "".join(ch.lower() for ch in dataset if ch.isalnum())
    return f"{stem}_model_results.csv"


def load_df(dataset, data_dir):
    if data_dir:
        csv_file = os.path.join(data_dir, dataset_to_filename(dataset))
        return pd.read_csv(csv_file)
    return generate_synthetic_fairness_data(dataset_name = dataset, n_splits = 30, n_seeds = 6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type = str, default = None,help = "Directory containing <dataset>_model_results.csv files.")
    args = parser.parse_args()

    for dataset in DATASETS:
        print(f"\n{'='*80} Analysing {dataset} {'='*80}")
        df = load_df(dataset, args.data_dir)

        agg = (
            df.groupby(["split_seed", "model"])["fairness"]
              .median()
              .unstack()
              .sort_index()
        )
        agg = agg.rename(columns=str.lower).dropna()

        model_cols = [c for c in ["gcn", "pna", "gin", "id_gin", "subgraphgnn"] if c in agg.columns]
        print(agg[model_cols] if model_cols else agg)

        stat, p_value = friedmanchisquare(*(agg[c] for c in model_cols))
        n_splits, k = agg[model_cols].shape
        kendalls_W = stat / (n_splits * (k - 1))

        print(f"Friedman statistic = {stat}, p = {p_value}")
        print(f"Kendall's W = {kendalls_W}\n")

if __name__ == "__main__":
    main()
