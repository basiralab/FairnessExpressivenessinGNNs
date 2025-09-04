"""
Qm9Utils.py
Downloads, processes, and produces PyTorch dataset for the QM9 dataset.
"""

import os
import random
from collections import Counter, defaultdict

import torch
from torch_geometric.datasets import QM9
from torch.utils.data import Dataset
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')

full_ds = None
smiles = None
scaffolds = None
filtered = None
counts = None

QM9_TARGETS= {
    'mu':       0,  # Dipole moment
    'alpha':    1,  # Isotropic polarizability
    'homo':     2,  # Highest occupied molecular orbital energy
    'lumo':     3,  # Lowest unoccupied molecular orbital energy
    'gap':      4,  # HOMO-LUMO gap
    'r2':       5,  # Electronic spatial extent
    'zpve':     6,  # Zero point vibrational energy
    'u0':       7,  # Internal energy at 0K
    'u':        8,  # Internal energy at 298.15K
    'h':        9,  # Enthalpy at 298.15K
    'g':        10, # Free energy at 298.15K
    'cv':       11, # Heat capacity at 298.15K
    'u0_atom':  12, # Atomization energy at 0K
    'u_atom':   13, # Atomization energy at 298.15K
    'h_atom':   14, # Atomization enthalpy at 298.15K
    'g_atom':   15, # Atomization free energy at 298.15K
    'a':        16, # Rotational constant A
    'b':        17, # Rotational constant B
    'c':        18, # Rotational constant C
}

class ScaffoldDataset(Dataset):
    def __init__(self, base_ds, indices, scaffolds):
        self.base_ds = base_ds
        self.indices = indices
        self.scaffolds = scaffolds

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        global_idx = self.indices[idx]
        data = self.base_ds[global_idx]
        data.global_idx = torch.tensor(global_idx)
        return data

    def get_scaffold(self, global_idx):
        return self.scaffolds[global_idx]

    def get_smiles(self, global_idx):
        return self.base_ds[global_idx].smiles

    @property
    def num_tasks(self):
        return self.base_ds.num_tasks if hasattr(self.base_ds, 'num_tasks') else 19

class SingleTaskWrapper(Dataset):
    def __init__(self, dataset, task_idx):
        self.dataset = dataset
        self.task_idx = task_idx

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        single = data.y[:, self.task_idx]
        data.y = single.view(1)
        return data
    
    def get_scaffold(self, global_idx):
        return self.dataset.get_scaffold(global_idx)

    def get_smiles(self, global_idx):
        return self.dataset.get_smiles(global_idx)

    @property
    def num_tasks(self):
        return 1

def make_split_indices(filtered_idx, ratios, seed):
    rng = random.Random(seed)
    idxs = filtered_idx.copy()
    rng.shuffle(idxs)
    n = len(idxs)
    n_tr = int(ratios[0] * n)
    n_val = int(ratios[1] * n)
    return idxs[:n_tr], idxs[n_tr:n_tr + n_val], idxs[n_tr + n_val:]

def get_qm9_splits(
    root,
    seed,
    ratios= (0.8, 0.1, 0.1),
    task = 'gap'
):
    processed_dir = os.path.join(root, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    split_file = os.path.join(processed_dir, f'splits_seed_{seed}.pt')
    mapping_file = os.path.join(processed_dir, 'idx_to_scaffold.pt')

    from DataUtils import murcko
    global full_ds
    global smiles
    global scaffolds
    global counts
    global filtered

    if (full_ds is None) or (smiles is None) or (scaffolds is None):
        full_ds = QM9(root)

        smiles = [d.smiles for d in full_ds]
        scaffolds = [murcko(s) for s in smiles]

    if not os.path.isfile(mapping_file):
        torch.save(scaffolds, mapping_file)

    if os.path.isfile(split_file):
        splits = torch.load(split_file, weights_only=False)
        train_idx, val_idx, test_idx = splits['train'], splits['val'], splits['test']
    else:
        if (counts is None) or (filtered is None):
            counts = Counter(s for s in scaffolds if s is not None)
            filtered = [i for i, scf in enumerate(scaffolds) if scf is not None and counts[scf] >= 2]

        rng = random.Random(seed)
        scf_to_idxs = defaultdict(list)
        for i in filtered:
            scf_to_idxs[scaffolds[i]].append(i)
        guaranteed = [rng.choice(idxs) for idxs in scf_to_idxs.values()]

        leftover = [i for i in filtered if i not in guaranteed]
        rng.shuffle(leftover)

        n = len(filtered)
        n_tr = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        extra_tr = max(n_tr - len(guaranteed), 0)

        train_idx = guaranteed + leftover[:extra_tr]
        val_idx = leftover[extra_tr: extra_tr + n_val]
        test_idx = leftover[extra_tr + n_val:]

        torch.save({'train': train_idx, 'val':   val_idx, 'test':  test_idx}, split_file)

    train_ds = ScaffoldDataset(full_ds, train_idx, scaffolds)
    val_ds   = ScaffoldDataset(full_ds, val_idx,   scaffolds)
    test_ds  = ScaffoldDataset(full_ds, test_idx,  scaffolds)

    if task is not None:
        key = task.lower()
        if key not in QM9_TARGETS:
            raise ValueError(f"Unknown QM9 task '{task}'. Available: {list(QM9_TARGETS.keys())}")
        task_idx = QM9_TARGETS[key]

        train_ds = SingleTaskWrapper(train_ds, task_idx)
        val_ds   = SingleTaskWrapper(val_ds,   task_idx)
        test_ds  = SingleTaskWrapper(test_ds,  task_idx)

    return train_ds, val_ds, test_ds
