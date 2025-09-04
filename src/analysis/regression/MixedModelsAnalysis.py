"""
MixedModelsAnalysis.py
Performs the regression analysis on the observations.
"""

import argparse
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from observations.GenerateObservations import generate_synthetic_fairness_data

warnings.filterwarnings('ignore')


def load_and_prepare_data(data_dir):
    if data_dir is None:
        combined_data = [
            generate_synthetic_fairness_data("Ames", 30, 3),
            generate_synthetic_fairness_data("ESOL", 30, 3),
            generate_synthetic_fairness_data("Lipophilicity", 30, 3),
            generate_synthetic_fairness_data("QM9", 30, 3),
            generate_synthetic_fairness_data("ZINC250k", 30, 3)
        ]
    else:
        data_path = Path(data_dir)
        
        datasets = {
            'Ames': ('ames_model_results.csv', 'AUROC'),
            'ESOL': ('esol_model_results.csv', 'RMSE'),
            'Lipophilicity': ('lipophilicity_model_results.csv', 'RMSE'),
            'QM9': ('qm9_model_results.csv', 'MAE'),
            'ZINC250k': ('zinc_model_results.csv', 'MAE')
        }
        
        combined_data = []
        
        for dataset_name, (filename, perf_col) in datasets.items():
            df = pd.read_csv(data_path / filename)
            df['dataset'] = dataset_name
            df = df.rename(columns = {perf_col: 'perf'})
            df = df[['dataset', 'model', 'split_seed', 'seed', 'perf', 'fairness']]
            combined_data.append(df)
        
    df = pd.concat(combined_data, ignore_index=True)
    
    expr_map = {
        "GCN": 0, "PNA": 0, # <1-WL
        "GIN": 1,           # =1-WL
        "ID_GIN": 2,        # >=1-WL, <3-WL
        "SubgraphGNN": 3    # <=3-WL
    }
    df["E"] = df["model"].map(expr_map)
    
    if df["E"].isna().any():
        unmapped = df[df["E"].isna()]["model"].unique()
        raise ValueError(f"Unmapped models: {unmapped}")
    
    df["dataset_split"] = df["dataset"] + "__" + df["split_seed"].astype(str)
    df["full_seed_id"] = (df["dataset"] + "__" + df["split_seed"].astype(str) + "__" + df["model"] + "__" + df["seed"].astype(str))
    
    df["E_c"] = df["E"] - df["E"].mean()
    eps = 1e-6
    df["logfair"] = np.log(df["fairness"] + eps)
    df["U_std"] = df.groupby("dataset")["logfair"].transform(
        lambda x: (x - x.mean()) / x.std(ddof = 0)
    )
    
    return df


def fit_mixed_model(df):
    md = smf.mixedlm(
        formula="U_std ~ 1 + E_c",
        data=df,
        groups=df["dataset"],
        re_formula="~ E_c",
        vc_formula={
            "split": "0 + C(dataset_split)",
            "seed": "0 + C(full_seed_id)"
        }
    )
    
    return md.fit(method="lbfgs", reml=True)


def print_results(model):
    beta_E = model.params["E_c"]
    ci_E = model.conf_int().loc["E_c"].tolist()
    
    print(f"\nFixed effect of expressiveness (beta_1): {beta_E}")
    print(f"95% CI: [{ci_E[0]}, {ci_E[1]}]")
    print(f"p-value: {model.pvalues['E_c']}")
    
    if np.isclose(beta_E, 0.0, atol = 1e-3):
        print("-> No real difference between higher expressiveness and better fairness")
    elif beta_E < 0:
        print("-> Higher expressiveness associated with better fairness")
    elif beta_E > 0:
        print("-> Higher expressiveness associated with worse fairness")
    
    print(f"\nDataset-specific slopes:")
    for ds, re_dict in sorted(model.random_effects.items()):
        slope_adj = re_dict.get('E_c', 0.0)
        total_slope = beta_E + slope_adj
        print(f"  {ds}: {total_slope}")


def create_plot(df, model):
    _create_dot_line(df, model)
    _create_dataset_boxplots(df, model)


def _create_dot_line(df, model):
    e_levels = np.sort(df["E"].unique())
    datasets = sorted(df["dataset"].unique())
    
    meds = (df.groupby(["dataset", "E"])["U_std"].median()
            .unstack("E").reindex(index = datasets, columns = e_levels))
    
    _, ax = plt.subplots(figsize = (10, 6))
    
    for ds in datasets:
        y = meds.loc[ds, e_levels].to_numpy(dtype = float)
        ax.plot(e_levels, y, marker = "o", linewidth = 2, label = ds)
    
    e_mean = float(df["E"].mean())
    fixed_trend = (float(model.fe_params["Intercept"]) + float(model.fe_params["E_c"]) * (e_levels - e_mean))
    ax.plot(e_levels, fixed_trend, linestyle="--", color="black", label="Fixed effect")
    
    ax.set_xticks(e_levels)
    ax.set_xlabel("Expressiveness Level")
    ax.set_ylabel("Standardized Log Fairness")
    ax.set_title("Dataset Trends Across Model Expressiveness")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.savefig('expressiveness_trends.png', dpi = 300, bbox_inches = 'tight')
    plt.show()


def _create_dataset_boxplots(df, model):
    lines = _build_regression_lines(model, df)
    
    datasets = sorted(df["dataset"].unique())
    e_levels = np.sort(df["E"].unique())
    e_mean = float(df["E"].mean())
    
    ylo, yhi = np.quantile(df["U_std"], [0.02, 0.98])
    pad = 0.1 * (yhi - ylo + 1e-9)
    ylims = (ylo - pad, yhi + pad)
    
    cmap = plt.get_cmap("tab10")
    ds_color = {ds: cmap(i % cmap.N) for i, ds in enumerate(datasets)}
    
    for ds in datasets:
        g = df[df["dataset"] == ds]
        if g.empty:
            continue
            
        e_ds = np.sort(g["E"].unique())
        data_vecs = [g.loc[g["E"] == e, "U_std"].to_numpy() for e in e_ds]
        positions = e_ds.astype(float)
        
        _, ax = plt.subplots(figsize = (7.0, 4.8))
        bp = ax.boxplot(
            data_vecs, positions = positions, widths = 0.6,
            patch_artist = True, manage_ticks = False, whis = 1.5, showfliers = False
        )
        col = ds_color[ds]
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_alpha(0.30)
            patch.set_edgecolor(col)
            patch.set_linewidth(1.2)
        for item in ["whiskers", "caps", "medians"]:
            for artist in bp[item]:
                artist.set_color(col)
                artist.set_linewidth(1.2)
        
        gline = lines[lines["dataset"] == ds].sort_values("E")
        ax.plot(gline["E"].to_numpy(), gline["y_hat"].to_numpy(), color = col, label = f"{ds}")
        
        yhat_fixed_ds = float(model.fe_params["Intercept"]) + float(model.fe_params["E_c"]) * (e_ds - e_mean)
        ax.plot(e_ds, yhat_fixed_ds, linestyle = "--", linewidth=2.5, color = "black", label = "Fixed effect")
        
        ax.set_xticks(e_levels)
        ax.set_xlim(e_levels.min() - 0.6, e_levels.max() + 0.6)
        ax.set_ylim(*ylims)
        ax.set_xlabel("Expressiveness level")
        ax.set_ylabel("U_std")
        ax.set_title(f"{ds}: box & whisker across E")
        ax.grid(True, axis = "y", alpha = 0.25)
        ax.legend(frameon = True)
        plt.tight_layout()
        plt.savefig(f'{ds}_box_and_whiskers_plot.png', dpi = 300, bbox_inches = 'tight')
        plt.show()


def _build_regression_lines(model, df):
    """Build dataset-specific regression lines from the mixed model."""
    
    b0 = float(model.fe_params["Intercept"])
    b1 = float(model.fe_params["E_c"])
    e_levels = np.sort(df["E"].unique())
    e_mean = float(df["E"].mean())
    
    rows = []
    re = model.random_effects
    
    for dataset in sorted(df["dataset"].unique()):
        dataset_re = re.get(dataset, {})
        ri = float(dataset_re.get("Intercept", 0.0))
        rs = float(dataset_re.get("E_c", 0.0))
        
        intercept = b0 + ri
        slope = b1 + rs
        
        for e in e_levels:
            ec = float(e) - e_mean
            y_hat = intercept + slope * ec
            rows.append((dataset, float(e), ec, y_hat, intercept, slope))
    
    return pd.DataFrame(rows, columns = ["dataset", "E", "E_c", "y_hat", "intercept", "slope"])


def main():
    parser = argparse.ArgumentParser(description = 'Mixed Effects Model Analysis')
    parser.add_argument('--data-dir', type = str, default = None, help = 'Directory containing CSV files')
    parser.add_argument('--plot', action = 'store_true', help = 'Create plots')
    parser.add_argument('--full-summary', action = 'store_true', help = 'Show full model summary')
    
    args = parser.parse_args()
    
    df = load_and_prepare_data(args.data_dir)
    print(f"Loaded {len(df)} observations from {df['dataset'].nunique()} datasets")
    
    model = fit_mixed_model(df)
    print_results(model)
    
    if args.full_summary:
        print(f"\n{model.summary()}")
    
    if args.plot:
        create_plot(df, model)
            

if __name__ == "__main__":
    main()