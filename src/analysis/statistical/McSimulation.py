"""
McSimulation.py
Runs Monte Carlo simulations using the synthetic data generator to approximate the power of our test.
"""

from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare
import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from observations.GenerateObservations import generate_synthetic_fairness_data

n_simulations = 1_000


def plot_power_varying_seeds_individual(dataset_names):
    # calculates power with varying number of seeds and median aggregation function
    seed_counts = [1, 4, 6, 10]
    split_values = list(range(2, 40))
    

    for dataset_name in tqdm.tqdm(dataset_names):
        plt.figure(figsize = (10, 6))

        for n_seeds in seed_counts:
            means, stds = [], []
            for n_splits in split_values:
                reps = 10
                per_rep = max(1, n_simulations // reps)
                pow_est = [
                    calculate_power(dataset_name, n_splits, n_seeds, per_rep, agg = "mean")
                    for _ in range(reps)
                ]
                pow_est = [x for x in pow_est if not np.isnan(x)]
                means.append(np.mean(pow_est) if pow_est else np.nan)
                stds.append(np.std(pow_est) if pow_est else np.nan)

            x = np.array(split_values)
            m = np.array(means, dtype = float)
            s = np.array(stds, dtype = float)

            plt.plot(x, m, marker = 'o', label = f'{n_seeds} seeds')
            good = np.isfinite(m) & np.isfinite(s)
            if good.any():
                plt.fill_between(x[good], m[good] - s[good], m[good] + s[good], alpha = 0.2)

        plt.axhline(0.8, linestyle = '--', color = 'red', alpha = 0.7, label = '80% Power')
        plt.xlabel('Number of Splits')
        plt.ylabel('Statistical Power')
        plt.title(f'Power Analysis: Varying Number of Seeds - {dataset_name}')
        plt.grid(True, alpha = 0.3)
        plt.legend()
        plt.ylim(0, 1)

        filename = f"power_analysis_seeds_{dataset_name}.png"
        plt.savefig(filename, dpi = 300, bbox_inches = 'tight')
        plt.close()


def plot_power_varying_aggregation_individual(dataset_names):
    # calculates power with varying aggrgation functions (mean vs median) and fixed 6 trainig seeds
    aggregations = ['mean', 'median']
    split_values = list(range(2, 40))
    n_seeds = 6

    for dataset_name in tqdm.tqdm(dataset_names):
        plt.figure(figsize=(10, 6))

        for agg in aggregations:
            means, stds = [], []
            for n_splits in split_values:
                reps = 10
                per_rep = max(1, n_simulations // reps)
                pow_est = [
                    calculate_power(dataset_name, n_splits, n_seeds, per_rep, agg=agg)
                    for _ in range(reps)
                ]
                pow_est = [x for x in pow_est if not np.isnan(x)]
                means.append(np.mean(pow_est) if pow_est else np.nan)
                stds.append(np.std(pow_est) if pow_est else np.nan)

            x = np.array(split_values)
            m = np.array(means, dtype=float)
            s = np.array(stds, dtype=float)

            plt.plot(x, m, marker = 'o', label = f'{agg.capitalize()} aggregation')
            good = np.isfinite(m) & np.isfinite(s)
            if good.any():
                plt.fill_between(x[good], m[good] - s[good], m[good] + s[good], alpha=0.2)

        plt.axhline(0.8, linestyle='--', color='red', alpha=0.7, label='80% Power')
        plt.xlabel('Number of Splits')
        plt.ylabel('Statistical Power')
        plt.title(f'Power Analysis: Mean vs Median Aggregation - {dataset_name}')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.ylim(0, 1)

        filename = f"power_analysis_aggregation_{dataset_name}.png"
        plt.savefig(filename, dpi = 300, bbox_inches = 'tight')
        plt.close()


def calculate_power(dataset_name, n_splits, n_seeds, n_simulations, agg = 'mean', alpha = 0.05):
    rejects = 0
    for _ in range(n_simulations):
        df = generate_synthetic_fairness_data(dataset_name, n_splits, n_seeds)

        gb = df.groupby(["split_seed", "model"])["fairness"]
        agg_df = gb.mean().reset_index() if agg == "mean" else gb.median().reset_index()

        pivot = agg_df.pivot(index = "split_seed", columns = "model", values = "fairness").sort_index()

        _, p = friedmanchisquare(*pivot.T.values)
        
        if p < alpha:
            rejects += 1
    return (rejects / n_simulations)


def main():
    dataset_names = ["AMES", "ESOL", "Lipophilicity", "QM9", "ZINC250k"]

    print(f"\nProcessing {len(dataset_names)} datasets: {', '.join(dataset_names)}")
    print("\nGenerating individual power analysis plots...")

    plot_power_varying_seeds_individual(dataset_names)
    plot_power_varying_aggregation_individual(dataset_names)

if __name__ == "__main__":
    main()
