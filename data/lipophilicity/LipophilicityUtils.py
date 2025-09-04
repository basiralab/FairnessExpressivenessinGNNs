"""
LipophilicityUtils.py
Downloads, processes, and produces PyTorch dataset for the Lipophilicity dataset.
"""

import os
import random
from collections import Counter, defaultdict

import torch
from torch_geometric.datasets import MoleculeNet
from torch.utils.data import Dataset
from rdkit import RDLogger

RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')

full_ds = None
smiles = None
scaffolds = None
filtered = None
counts = None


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

        data.global_idx = torch.tensor([global_idx], dtype = torch.long)
        data.split_idx = torch.tensor([idx], dtype = torch.long)
        data.graph_id = str(global_idx)
        return data

    def get_scaffold(self, global_idx):
        return self.scaffolds[global_idx]

    def get_smiles(self, global_idx):
        if self.base_ds[global_idx].smiles is None: raise Exception("SMILES is None")
        return self.base_ds[global_idx].smiles

    @property
    def num_tasks(self):
        return 1

def get_lipophilicity_splits(
    root,
    seed,
    ratios=(0.8, 0.1, 0.1),
):
    from DataUtils import murcko, from_smiles_with_smiles
    global full_ds, smiles, scaffolds, counts, filtered

    processed_dir = os.path.join(root, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    split_file = os.path.join(processed_dir, f'lipo_splits_seed_{seed}.pt')
    mapping_file = os.path.join(processed_dir, 'lipo_idx_to_scaffold.pt')

    if full_ds is None or smiles is None or scaffolds is None:
        full_ds = MoleculeNet(
            root = root,
            name = 'Lipo',
            from_smiles=from_smiles_with_smiles,
        )

        smiles = [d.smiles for d in full_ds]
        scaffolds = [murcko(s) for s in smiles]

    if not os.path.isfile(mapping_file):
        torch.save(scaffolds, mapping_file)

    if os.path.isfile(split_file):
        splits = torch.load(split_file, weights_only=False)
        train_idx = splits['train']
        val_idx = splits['val']
        test_idx = splits['test']
    else:
        counts   = Counter(s for s in scaffolds if s is not None)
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
        extra = max(n_tr - len(guaranteed), 0)

        train_idx = guaranteed + leftover[:extra]
        val_idx = leftover[extra: extra + n_val]
        test_idx = leftover[extra + n_val:]

        torch.save({'train': train_idx, 'val': val_idx, 'test': test_idx}, split_file)

    train_ds = ScaffoldDataset(full_ds, train_idx, scaffolds)
    val_ds   = ScaffoldDataset(full_ds, val_idx,   scaffolds)
    test_ds  = ScaffoldDataset(full_ds, test_idx,  scaffolds)

    return train_ds, val_ds, test_ds