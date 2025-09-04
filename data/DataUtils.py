"""
DataUtils.py
Utility functions for the datasets.
Defines dataset specific parameters.
Defines the main entry point to all datasets `get_dataset_loaders`.
"""

from torch_geometric.utils import from_smiles as _from_smiles
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

from zinc.ZincUtils import get_zinc250k_splits
from qm9.Qm9Utils import get_qm9_splits
from lipophilicity.LipophilicityUtils import get_lipophilicity_splits
from esol.EsolUtils import get_esol_splits
from ames.AmesUtils import get_ames_splits
from lipophilicity.LipophilicityEgo import LipoEgoDataset
from lipophilicity.LipophilicityJointDataset import LipoJointDataset, joint_collate as lipo_joint_collate
from esol.EsolEgo import EsolEgoDataset
from esol.EsolJoinDataset import EsolJointDataset, joint_collate as esol_joint_collate
from ames.AmesEgo import AmesEgoDataset
from ames.AmesJointDataset import AmesJointDataset, joint_collate as ames_joint_collate


DATASET_CONFIGS = {
    'zinc': {
        'split_func': get_zinc250k_splits,
        'default_params': {
            'csv_name': "250k_rndm_zinc_drugs_clean_3.csv",
            'compute_target': True
        }
    },
    'qm9': {
        'split_func': get_qm9_splits,
        'default_params': {
            'task': 'gap'
        }
    },
    'lipophilicity': {
        'split_func': get_lipophilicity_splits,
        'ego_class': LipoEgoDataset,
        'joint_class': LipoJointDataset,
        'joint_collate': lipo_joint_collate,
        'default_params': {},
        'k_hop': 2
    },
    'esol': {
        'split_func': get_esol_splits,
        'ego_class': EsolEgoDataset, 
        'joint_class': EsolJointDataset,
        'joint_collate': esol_joint_collate,
        'default_params': {},
        'k_hop': 2
    },
    'ames': {
        'split_func': get_ames_splits,
        'ego_class': AmesEgoDataset,
        'joint_class': AmesJointDataset, 
        'joint_collate': ames_joint_collate,
        'default_params': {},
        'k_hop': 4
    }
}

def get_dataset_loaders(
    ds_name,
    root,
    seed = 42,
    ratios = (0.8, 0.1, 0.1),
    batch_size = 32,
    num_workers = 3,
    dataset_params = None,
    loader_params = None,
    base_only = True
):
    ds_name = ds_name.lower()
    
    if ds_name not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset: {ds_name}. Supported datasets: {list(DATASET_CONFIGS.keys())}")
    
    config = DATASET_CONFIGS[ds_name]
    
    params = config['default_params'].copy()
    if dataset_params:
        params.update(dataset_params)
    
    default_loader_params = {
        'batch_size': batch_size,
        'num_workers': num_workers,
        'shuffle': True,
        'drop_last': False
    }
    if loader_params:
        default_loader_params.update(loader_params)
    
    print(f"Loading {ds_name} dataset...")
    train_ds, val_ds, test_ds = config['split_func'](
        root=root,
        seed=seed, 
        ratios=ratios,
        **params
    )
    
    train_ds.split = 'train'
    val_ds.split = 'val'
    test_ds.split = 'test'
    
    if base_only:
        from torch_geometric.data import DataLoader # we need to use different DataLoaders for base and subgraph
        print(f"Creating base data loaders for {ds_name}...")
        
        train_loader = DataLoader(
            train_ds,
            **{**default_loader_params, 'shuffle': True}
        )
        val_loader = DataLoader(
            val_ds,
            **{**default_loader_params, 'shuffle': False}
        )
        test_loader = DataLoader(
            test_ds,
            **{**default_loader_params, 'shuffle': False}
        )
        
        return {
            'train': train_loader,
            'val': val_loader, 
            'test': test_loader
        }
    else:
        from torch.utils.data import DataLoader
        print(f"Creating ego subgraph datasets for {ds_name} (k={config['k_hop']})...")

        for ds, name in zip([train_ds, val_ds, test_ds], ["train", "val", "test"]):
            ds.split = name
            
        train_ego = config['ego_class'](train_ds, k=config['k_hop'], split_seed=seed)
        val_ego = config['ego_class'](val_ds, k=config['k_hop'], split_seed=seed)
        test_ego = config['ego_class'](test_ds, k=config['k_hop'], split_seed=seed)
        
        train_joint = config['joint_class'](train_ds, train_ego)
        val_joint = config['joint_class'](val_ds, val_ego)
        test_joint = config['joint_class'](test_ds, test_ego)
        
        train_loader = DataLoader(
            train_joint,
            collate_fn=config['joint_collate'],
            **{**default_loader_params, 'shuffle': True}
        )
        val_loader = DataLoader(
            val_joint,
            collate_fn=config['joint_collate'],
            **{**default_loader_params, 'shuffle': False}
        )
        test_loader = DataLoader(
            test_joint,
            collate_fn=config['joint_collate'],
            **{**default_loader_params, 'shuffle': False}
        )
        
        return {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }


def from_smiles_with_smiles(s):
    d = _from_smiles(s)
    d.smiles = s
    return d


def murcko(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        scf = MurckoScaffold.GetScaffoldForMol(mol)
    except Exception:
        return None
    if scf is None:
        return None
    scf_smiles = Chem.MolToSmiles(scf, isomericSmiles=False)
    return scf_smiles or None
