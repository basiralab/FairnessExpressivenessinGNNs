"""
Kendall.py
Runs analytical analysis of the power of our test using a Kendall W approximation.
"""

import argparse, os, sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import f, ncf, friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from observations.GenerateObservations import generate_synthetic_fairness_data

DATASETS = ["AMES", "ESOL", "Lipophilicity", "QM9", "ZINC250k"]
PREFERRED_MODELS = ["gcn", "pna", "gin", "id_gin", "subgraphgnn"]
max_splits = 50
alpha = 0.05


def dataset_to_filename(dataset):
    stem = "".join(ch.lower() for ch in dataset if ch.isalnum())
    return f"{stem}_model_results.csv"


def load_df(dataset, data_dir):
    if data_dir:
        csv_file = os.path.join(data_dir, dataset_to_filename(dataset))
        return pd.read_csv(csv_file)
    return generate_synthetic_fairness_data(dataset_name=dataset, n_splits=30, n_seeds=6)


def analyze_dataset(dataset, df):
    md = df.copy()
    md['model'] = md['model'].str.lower()

    agg = (
        md.groupby(['split_seed', 'model'])['fairness']
          .median()
          .unstack()
    )
    cols = [c for c in PREFERRED_MODELS if c in agg.columns] or list(agg.columns)
    agg = agg[cols].dropna()
    rows, cols = agg.shape
    Q, p = friedmanchisquare(*[agg[c].to_numpy() for c in agg.columns])
    W = Q / (rows * (cols - 1))

    return {'dataset': dataset, 'W': float(W), 'k': int(cols), 'n_pilot': int(rows), 'p_value': float(p)}


def calculate_and_print_power_values(results):
    print(f"\n{'='*80}\npower values\n{'='*80}")

    for result in results:
        W = result['W']; k = result['k']; name = result['dataset']

        df1 = k - 1
        print(f"\n{name} (W={W}, k={k}):")
        print("Splits\tPower")

        prev_power = None
        for n in range(2, max_splits + 1):
            df2 = (k - 1) * (n - 1)
            crit = f.ppf(1 - alpha, df1, df2)
            lam  = (W / (1.0 - W)) * df2
            power = 1.0 - ncf.cdf(crit, df1, df2, lam)
            print(f"{n}\t{power}")
            if prev_power is not None and prev_power < 0.8 <= power:
                print(f"\t80% power first achieved at {n} splits")
            prev_power = power


def plot_combined_power_curves(results):
    fig, ax = plt.subplots(figsize=(12, 8))

    splits = np.arange(2, max_splits + 1)
    for result in results:
        W = result['W']; k = result['k']; name = result['dataset']

        df1 = k - 1
        df2 = (k - 1) * (splits - 1)
        crit = f.ppf(1 - alpha, df1, df2)
        lam  = (W / (1.0 - W)) * df2
        power = 1.0 - ncf.cdf(crit, df1, df2, lam)

        ax.plot(splits, power, linewidth = 2, label = f'{name} (W={W})')

    ax.axhline(0.8, linestyle='--', label='80% Power Threshold')
    ax.set_xlabel('Number of Data Splits (blocks)')
    ax.set_ylabel('Statistical Power')
    ax.set_title('Power vs. Number of Data Splits (Iman-Davenport, noncentral F)')
    ax.legend()
    ax.set_ylim(0, 1)
    ax.set_xlim(2, max_splits)
    plt.tight_layout()
    plt.show()
    plt.savefig("analitical_power_lines.png", dpi = 300, bbox_inches = 'tight')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type = str, default = None, help = "Directory containing <dataset>_model_results.csv. If omitted, it will use synthetic data.")
    args = parser.parse_args()

    results = []

    for dataset in DATASETS:
        df = load_df(dataset, args.data_dir)
        result = analyze_dataset(dataset, df)
        results.append(result)

    calculate_and_print_power_values(results)
    plot_combined_power_curves(results)



if __name__ == "__main__":
    main()
