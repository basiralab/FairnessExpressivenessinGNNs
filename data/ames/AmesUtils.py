"""
AmesUtils.py
Downloads, processes, and produces PyTorch dataset for the Ames dataset.
"""

import os
import random
from collections import Counter, defaultdict
import sys

import torch
from torch.utils.data import Dataset
from rdkit import Chem
from rdkit import RDLogger
from tdc.single_pred import Tox

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../')))

RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')

full_ds_ames = None
smiles_ames = None
scaffolds_ames = None
counts_ames = None
filtered_ames = None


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

        data.global_idx = torch.tensor([global_idx], dtype=torch.long)
        data.split_idx = torch.tensor([idx], dtype = torch.long)
        data.graph_id = str(global_idx)
        return data

    def get_scaffold(self, global_idx):
        return self.scaffolds[global_idx]

    def get_smiles(self, global_idx):
        if self.base_ds[global_idx].smiles is None: raise Exception("SMILES is None for AMES, this should not be the case")
        return self.base_ds[global_idx].smiles

    @property
    def num_tasks(self):
        return 1
 
def get_ames_splits(
    root,
    seed,
    ratios=(0.8, 0.1, 0.1),
):
    from DataUtils import from_smiles_with_smiles, murcko
    global full_ds_ames, smiles_ames, scaffolds_ames, counts_ames, filtered_ames

    processed_dir = os.path.join(root, 'processed')
    os.makedirs(processed_dir, exist_ok = True)
    split_file = os.path.join(processed_dir, f'ames_splits_seed_{seed}.pt')
    mapping_file = os.path.join(processed_dir, 'ames_idx_to_scaffold.pt')

    if full_ds_ames is None or smiles_ames is None or scaffolds_ames is None:
        df = Tox(name = 'AMES', path = root).get_data()
        data_list = []
        smiles_ames = []
        scaffolds_ames = []

        for smi, y in zip(df['Drug'].tolist(), df['Y'].tolist()):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                smiles_ames.append(None)
                scaffolds_ames.append(None)
                continue
            try:
                data = from_smiles_with_smiles(smi)
            except Exception:
                smiles_ames.append(None)
                scaffolds_ames.append(None)
                continue

            data.y = torch.tensor([int(y)], dtype=torch.long)
            data_list.append(data)
            smiles_ames.append(smi)
            scaffolds_ames.append(murcko(smi))

        full_ds_ames = _ListData(data_list)

    if not os.path.isfile(mapping_file):
        torch.save(scaffolds_ames, mapping_file)

    if os.path.isfile(split_file):
        splits = torch.load(split_file, weights_only=False)
        train_idx = splits['train']
        val_idx = splits['val']
        test_idx = splits['test']
    else:
        kept_scaffolds = []
        kept_indices = []
        k = 0
        for i, scf in enumerate(scaffolds_ames):
            mol = Chem.MolFromSmiles(smiles_ames[i]) if smiles_ames[i] else None
            if mol is None:
                continue
            kept_scaffolds.append(scf)
            kept_indices.append(k)
            k += 1

        counts_ames = Counter(s for s in kept_scaffolds if s is not None)
        filtered_ames = [idx for idx, scf in zip(kept_indices, kept_scaffolds)
                         if scf is not None and counts_ames[scf] >= 2]

        rng = random.Random(seed)
        scf_to_idxs = defaultdict(list)
        for i, scf in zip(filtered_ames, [kept_scaffolds[kept_indices.index(i)] for i in filtered_ames]):
            scf_to_idxs[scf].append(i)
        guaranteed = [rng.choice(idxs) for idxs in scf_to_idxs.values()]

        leftover = [i for i in filtered_ames if i not in guaranteed]
        rng.shuffle(leftover)

        n = len(filtered_ames)
        n_tr = int(ratios[0] * n)
        n_val = int(ratios[1] * n)
        extra = max(n_tr - len(guaranteed), 0)

        train_idx = guaranteed + leftover[:extra]
        val_idx = leftover[extra: extra + n_val]
        test_idx = leftover[extra + n_val:]

        torch.save({'train': train_idx, 'val': val_idx, 'test': test_idx}, split_file)

    train_ds = ScaffoldDataset(full_ds_ames, train_idx, scaffolds_ames)
    val_ds = ScaffoldDataset(full_ds_ames, val_idx,   scaffolds_ames)
    test_ds = ScaffoldDataset(full_ds_ames, test_idx,  scaffolds_ames)

    return train_ds, val_ds, test_ds


class _ListData(Dataset):
    def __init__(self, data_list):
        self._data = data_list
    def __len__(self):
        return len(self._data)
    def __getitem__(self, idx):
        return self._data[idx]