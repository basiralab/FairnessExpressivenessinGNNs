"""
Wilcoxon.py
Performs the Wilcoxon Signed Ranked statistical tests on all pairs of models on observations.
"""

import argparse, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from itertools import combinations
from scipy.stats import wilcoxon, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observations.GenerateObservations import generate_synthetic_fairness_data

DATASETS = ["AMES", "ESOL", "Lipophilicity", "QM9", "ZINC250k"]
PREFERRED_MODELS = ["gcn", "pna", "gin", "id_gin", "subgraphgnn"]


def dataset_to_filename(dataset):
    stem = "".join(ch.lower() for ch in dataset if ch.isalnum())
    return f"{stem}_model_results.csv"


def load_df(dataset, data_dir):
    if data_dir:
        csv_file = os.path.join(data_dir, dataset_to_filename(dataset))
        return pd.read_csv(csv_file)
    return generate_synthetic_fairness_data(dataset_name = dataset, n_splits = 30, n_seeds = 6)


def pairwise_wilcoxon_table(agg):
    results = []
    for m1, m2 in combinations(agg.columns, 2):
        col_m1, col_m2 = agg[m1].to_numpy(), agg[m2].to_numpy()

        differences = col_m1 - col_m2
        differences = differences[differences != 0] # test assumes diffs are non zero (will likely not happen in continuous meassurements for us)
        total = differences.size

        _, p = wilcoxon(col_m1, col_m2, alternative = "two-sided", zero_method = "wilcox")

        ranks = rankdata(np.abs(differences))
        total = total * (total + 1) / 2
        m1_better = differences < 0
        W_plus = ranks[m1_better].sum()
        r_rb = (2 * W_plus - total) / total
        CL = (r_rb + 1) / 2

        results.append(
            {"Model A": m1, "Model B": m2, "p_raw": p, "r_rank_biserial": r_rb, "CL_A_better": CL}
        )
    return pd.DataFrame(results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type = str, default = None, help = "Directory with <dataset>_model_results.csv. If omitted, it will use synthetic data.")
    args = ap.parse_args()

    for dataset in DATASETS:
        df = load_df(dataset, args.data_dir)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df["model"] = df["model"].str.lower()

        agg = (
            df.groupby(["split_seed", "model"])["fairness"]
            .median()
            .unstack()
        )
        cols = [c for c in PREFERRED_MODELS if c in agg.columns]
        agg = agg[cols].dropna()
        
        res = pairwise_wilcoxon_table(agg)
        print(res.to_latex(index = False, float_format = lambda x: f"{x}"))


if __name__ == "__main__":
    main()
