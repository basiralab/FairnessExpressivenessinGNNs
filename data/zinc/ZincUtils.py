"""
ZincUtils.py
Downloads, processes, and produces PyTorch dataset for the Zinc dataset.

Code partially extracted from: https://github.com/MangoKiller/MolTC/blob/main/faguangtuan.py
Specifically we took the allowable_features and mol_to_graph_data_obj_simple definitions.
"""

import os
import random
from collections import Counter, defaultdict
import numpy as np

import torch
from torch.utils.data import Dataset
from rdkit import Chem
from rdkit import RDLogger

import pandas as pd
from torch_geometric.data import Data

RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')

allowable_features = {
    'possible_atomic_num_list' : list(range(0, 119)),
    'possible_formal_charge_list' : [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    'possible_chirality_list' : [
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.rdchem.ChiralType.CHI_OTHER
    ],
    'possible_hybridization_list' : [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        Chem.rdchem.HybridizationType.UNSPECIFIED
    ],
    'possible_is_aromatic_list': [False, True],
    'possible_is_in_ring_list': [False, True],
    'possible_number_radical_e_list': [0, 1, 2, 3, 4],
    'possible_numH_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'possible_implicit_valence_list' : [0, 1, 2, 3, 4, 5, 6],
    'possible_degree_list' : [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'possible_bonds' : [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC
    ],
    'possible_bond_dirs' : [
        Chem.rdchem.BondDir.NONE,
        Chem.rdchem.BondDir.ENDUPRIGHT,
        Chem.rdchem.BondDir.ENDDOWNRIGHT
    ],
    'possible_bond_stereo_list': [
        'STEREONONE',
        'STEREOZ',
        'STEREOE',
        'STEREOCIS',
        'STEREOTRANS',
        'STEREOANY',
    ],
    'possible_is_conjugated_list': [False, True]
}

full_ds    = None
smiles     = None
scaffolds  = None
counts     = None
filtered   = None


def mol_to_graph_data_obj_simple(mol):
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_feature = [
            allowable_features['possible_atomic_num_list'].index(atom.GetAtomicNum()),
            allowable_features['possible_chirality_list'].index(atom.GetChiralTag())
        ]
        atom_features_list.append(atom_feature)
    x = torch.tensor(np.array(atom_features_list), dtype=torch.long)

    num_bond_features = 2
    if mol.GetNumBonds() > 0:
        edges_list = []
        edge_features_list = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_feature = [
                allowable_features['possible_bonds'].index(bond.GetBondType()),
                allowable_features['possible_bond_dirs'].index(bond.GetBondDir())
            ]
            edges_list.append((i, j))
            edge_features_list.append(edge_feature)
            edges_list.append((j, i))
            edge_features_list.append(edge_feature)

        edge_index = torch.tensor(np.array(edges_list).T, dtype=torch.long)
        edge_attr = torch.tensor(np.array(edge_features_list), dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, num_bond_features), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def cycles_penalty(mol):
    cycle_list = mol.GetRingInfo().AtomRings()
    max_cycle = max((len(c) for c in cycle_list), default=0)
    return max(0, max_cycle - 6)


class _ZINC250kBase(Dataset):
    def __init__(self, csv_path, compute_target = True):
        self.df = pd.read_csv(csv_path)
        if compute_target:
            if 'SAS' in self.df.columns:
                self._sas_col = 'SAS'
            elif 'SA' in self.df.columns:
                self._sas_col = 'SA'
            else:
                raise ValueError(
                    "Could not find 'SAS' or 'SA' column in ZINC250k CSV for target computation."
                )
            if 'logP' not in self.df.columns:
                raise ValueError("Could not find 'logP' column in ZINC250k CSV for target computation.")
        self.compute_target = compute_target

        if 'smiles' not in self.df.columns:
            raise ValueError("CSV must contain a 'smiles' column.")
        self._smiles = self.df['smiles'].tolist()

    def __len__(self):
        return len(self._smiles)

    def __getitem__(self, idx):
        s = self._smiles[idx]
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            mol = Chem.MolFromSmiles('')

        d = mol_to_graph_data_obj_simple(mol)
        d.smiles = s

        if self.compute_target:
            if mol is not None and s is not None and len(s) > 0:
                try:
                    logp = float(self.df.at[idx, 'logP'])
                    sas = float(self.df.at[idx, self._sas_col])
                    yval = logp - sas - cycles_penalty(mol)
                except Exception:
                    yval = 0.0
            else:
                yval = 0.0
            d.y = torch.tensor([yval], dtype=torch.float)

        return d

    @property
    def smiles(self):
        return self._smiles


class ScaffoldDataset(Dataset):
    def __init__(self, base_ds, indices, scaffolds):
        self.base_ds = base_ds
        self.indices = indices
        self.scaffolds = scaffolds

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx: int):
        global_idx = self.indices[idx]
        data = self.base_ds[global_idx]

        data.global_idx = torch.tensor([global_idx], dtype = torch.long)
        data.split_idx = torch.tensor([idx], dtype = torch.long)
        data.graph_id = str(global_idx)
        return data

    def get_scaffold(self, global_idx):
        return self.scaffolds[global_idx]

    def get_smiles(self, global_idx):
        return self.base_ds.smiles[global_idx]

    @property
    def num_tasks(self):
        return 1


def get_zinc250k_splits(
    root,
    seed,
    ratios = (0.8, 0.1, 0.1),
    csv_name = "250k_rndm_zinc_drugs_clean_3.csv",
    compute_target = True,
):
    from DataUtils import murcko
    global full_ds, smiles, scaffolds, counts, filtered

    raw_csv = os.path.join(root, 'raw', csv_name) if os.path.isdir(os.path.join(root, 'raw')) else os.path.join(root, csv_name)
    processed_dir = os.path.join(root, 'processed')
    os.makedirs(processed_dir, exist_ok=True)

    split_file = os.path.join(processed_dir, f'zinc250k_splits_seed_{seed}.pt')
    mapping_file = os.path.join(processed_dir, 'zinc250k_idx_to_scaffold.pt')

    full_ds = _ZINC250kBase(raw_csv, compute_target=compute_target)

    if full_ds is None or smiles is None or scaffolds is None:
        smiles    = full_ds.smiles
        scaffolds = [murcko(s) for s in smiles]

    if not os.path.isfile(mapping_file):
        torch.save(scaffolds, mapping_file)

    if os.path.isfile(split_file):
        splits = torch.load(split_file, weights_only=False)
        train_idx = splits['train']
        val_idx = splits['val']
        test_idx = splits['test']
    else:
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
        extra = max(n_tr - len(guaranteed), 0)

        train_idx = guaranteed + leftover[:extra]
        val_idx = leftover[extra: extra + n_val]
        test_idx = leftover[extra + n_val:]

        torch.save({'train': train_idx, 'val': val_idx, 'test': test_idx}, split_file)

    train_ds = ScaffoldDataset(full_ds, train_idx, scaffolds)
    val_ds = ScaffoldDataset(full_ds, val_idx,   scaffolds)
    test_ds = ScaffoldDataset(full_ds, test_idx,  scaffolds)

    return train_ds, val_ds, test_ds
