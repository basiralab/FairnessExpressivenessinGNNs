import os
import numpy as np
import pandas as pd
import warnings
import json

warnings.filterwarnings('ignore')

rng = np.random.default_rng()

def _get_params():
    with open(os.path.join(os.path.dirname(__file__), 'synthetic.json'), 'r') as file:
        data = json.load(file)
    return data

def generate_synthetic_fairness_data(dataset_name, n_splits, n_seeds):
    params = _get_params()[dataset_name]
    models = params["models"]
    means = np.asarray(params["model_means"], dtype = float)
    variances = np.asarray(params["model_variances"], dtype = float)
    block_var = float(params["block_variance"])
    n_models = len(means)

    block_effects = rng.normal(loc=0.0, scale = np.sqrt(block_var), size = n_splits)

    stds = np.sqrt(variances)[:, None, None]
    eps = rng.normal(size = (n_models, n_splits, n_seeds)) * stds

    fairness = means[:, None, None] + block_effects[None, :, None] + eps 
    fairness = np.clip(fairness, 1e-3, None)

    model_col = np.repeat(np.array(list(models)), n_splits * n_seeds)
    split_col = np.tile(np.repeat(np.arange(n_splits), n_seeds), n_models)
    seed_col = np.tile(np.arange(n_seeds), n_models * n_splits)

    df = pd.DataFrame(
        {
            "model": model_col,
            "split_seed": split_col,
            "seed": seed_col,
            "fairness": fairness.reshape(-1),
        }
    )
    df.insert(0, "dataset", dataset_name)
    return df
