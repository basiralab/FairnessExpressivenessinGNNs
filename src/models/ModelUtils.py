"""
ModelUtils.py
Simple util functions for the models.
Mainly used to initialise the models based on the provided dataset function.
MODEL_CONFIGS define all the model initialisations per dataset to keep functions general.
"""

import glob
import json
import os
import sys
import torch
from torch_geometric.nn import PNAConv

from models.GCN import GCN
from models.GIN import GIN
from models.SubgraphGNN import SubgraphGNN
from models.ID_GIN import ID_GIN
from models.PNA import PNA

sys.path.extend([os.path.abspath(p) for p in ["../../data"]])

from data.DataUtils import DATASET_CONFIGS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(os.path.join(os.path.dirname(__file__), 'ModelConfigs.json'), 'r') as file:
    MODEL_CONFIGS = json.load(file)


def get_model(
    model_name,
    ds_name,
    split_seed,
    model_seed, 
     load_checkpoint = False,
    hid_dim = None,
    num_layers = None,
    checkpoint_dir = None,
    **model_kwargs
):
    train_ds, val_ds, test_ds = DATASET_CONFIGS[ds_name]['split_func'](
        root=f"../../data/{ds_name}",
        seed=split_seed,
    )

    optimal_params = MODEL_CONFIGS[model_name]['params'][ds_name].copy()
    optimal_params = _setup_edge_attr(train_ds, optimal_params)
    in_dim = train_ds[0].x.size(1)
    
    # override with user values (if given)
    if hid_dim is not None:
        optimal_params['hid_dim'] = hid_dim
    if num_layers is not None:
        optimal_params['num_layers'] = num_layers
    
    optimal_params.update(model_kwargs)
    
    final_hid_dim = optimal_params['hid_dim']
    final_num_layers = optimal_params['num_layers']

    model = None

    if model_name == 'gcn':
        model = GCN(
            in_dim = in_dim,
            **optimal_params
        )
    elif model_name == 'gin':
        model = GIN(
            in_dim = in_dim,
            **optimal_params
        )
    elif model_name == 'id_gin':
        all_ds = [train_ds, val_ds, test_ds]
        max_nodes = max(
            data.num_nodes
            for ds in all_ds
            for data in ds
        )
        
        model = ID_GIN(
            in_dim = in_dim,
            max_nodes = max_nodes,
            **optimal_params
        )
    elif model_name == 'pna':
        from torch_geometric.data import DataLoader
        temp_loader = DataLoader(train_ds, batch_size=1028, shuffle=True)
        deg = PNAConv.get_degree_histogram(temp_loader)
        del temp_loader
        
        model = PNA(
            in_dim = in_dim,
            deg = deg,
            **optimal_params
        )
    elif model_name == 'subgraphgnn':
        model = SubgraphGNN(
            in_dim = in_dim,
            **optimal_params
        )
        
    if model is None:
        raise ValueError(f"Failed to initialize model {model_name}")

    model.hid_dim = final_hid_dim
    model.num_layers = final_num_layers

    if load_checkpoint:
        model = _load_checkpoint(
            model, ds_name, split_seed, model_seed, 
            checkpoint_dir
        )

    model = model.to(device)
    
    return model

def _setup_edge_attr(train_ds, optimal_params):
    sample = train_ds[0]
    eattr = getattr(sample, "edge_attr", None)

    if eattr is not None:
        if eattr.dtype.is_floating_point:
            optimal_params['bond_encoding'] = 'type_only'
            optimal_params['num_bond_types'] = eattr.size(-1)
        else:
            if eattr.ndim == 1:
                optimal_params['bond_encoding'] = 'type_only'
                optimal_params['num_bond_types'] = int(eattr.max().item()) + 1
            elif eattr.ndim == 2:
                optimal_params.setdefault('bond_encoding', 'type_only')
                if optimal_params['bond_encoding'] == 'type_dir' and eattr.size(1) >= 2:
                    optimal_params['num_bond_types'] = int(eattr[:, 0].max().item()) + 1
                    optimal_params['num_bond_dirs']  = int(eattr[:, 1].max().item()) + 1
                else:
                    optimal_params['num_bond_types'] = int(eattr[:, 0].max().item()) + 1

    return optimal_params

def _load_checkpoint(
    model,
    ds_name,
    split_seed,
    model_seed,
    checkpoint_dir
):
    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), 
            f"../scripts/models_{ds_name}"
        )
    
    if not os.path.exists(checkpoint_dir):
        print(f"Checkpoint directory not found: {checkpoint_dir}")
        return model
    
    model_name_for_file = model.name()
    pattern = os.path.join(
        checkpoint_dir, 
        f"{model_name_for_file}_*_split{split_seed}_seed{model_seed}.pth"
    )
    all_ckpts = glob.glob(pattern)
    
    if not all_ckpts:
        print(f"No checkpoint found matching pattern: {pattern}")
        return model

    best_ckpt = min(all_ckpts, key = lambda x: _extract_metric_from_filename(model_name_for_file, ds_name, x))

    try:
        state_dict = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        print(f"Successfully loaded checkpoint: {best_ckpt}")
    except Exception as e:
        print(f"Error loading checkpoint {best_ckpt}: {e}")
        return model

    return model

def _extract_metric_from_filename(model_name, ds_name, path):
    fname = os.path.basename(path)
    remainder = fname.replace(f"{model_name}_", "").replace(".pth", "")
    if ds_name in remainder:
        remainder = remainder.replace(f"{ds_name}_", "")

    metric_str = remainder.split("_")[0]
    return float(metric_str)
