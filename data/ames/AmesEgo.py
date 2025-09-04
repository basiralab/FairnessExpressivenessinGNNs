"""
AmesEgo.py
Extracts the rooted ego subgraphs from the base dataset provided - Ames
"""

import os

import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import k_hop_subgraph
from rdkit import RDLogger
import tqdm

RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')


class AmesEgoDataset(InMemoryDataset):
    def __init__(
        self,
        base_ds,
        k=3,
        transform = None,
        pre_transform = None,
        split_seed = 0,
    ):
        self.base_ds = base_ds
        self.k = k
        self.split_seed = split_seed

        split_name = getattr(base_ds, "split", None) or "full"

        base_dir = os.path.dirname(__file__)
        self.root = os.path.join(base_dir, f"processed_ames_ego", split_name)

        super().__init__(self.root, transform, pre_transform)

        self.data, self.slices = torch.load(self.processed_paths[0], mmap = True, weights_only = False)

    @property
    def processed_file_names(self):
        split_name = getattr(self.base_ds, "split", None) or "full"
        return [f"ames_{self.k}hop_{split_name}_seed{self.split_seed}_n{len(self.base_ds)}.pt"]

    def process(self):
        subgraphs = []

        for mol_idx, mol in tqdm.tqdm(enumerate(self.base_ds), total = len(self.base_ds), desc = f"Extracting {self.k}-hop ego-nets ({getattr(self.base_ds,'split','full')})"):
            gid = getattr(mol, "graph_id", str(mol_idx))
            num_nodes = mol.num_nodes

            for root_atom in range(num_nodes):
                subset, edge_index_sub, mapping, edge_mask = k_hop_subgraph(
                    root_atom,
                    self.k,
                    mol.edge_index,
                    relabel_nodes=True,
                    num_nodes=num_nodes
                )

                edge_attr_sub = None
                if getattr(mol, "edge_attr", None) is not None:
                    edge_attr_sub = mol.edge_attr[edge_mask]

                sg = Data(
                    x = mol.x[subset],
                    edge_index = edge_index_sub,
                    edge_attr = edge_attr_sub,
                    y = mol.y.clone(),
                )

                sg.graph_id = gid
                sg.root_atom_idx = torch.tensor([root_atom], dtype = torch.long)
                sg.root_index = torch.tensor([int(mapping)], dtype = torch.long)
                sg.sub_to_parent_node = torch.tensor(subset, dtype = torch.long)
                sg.parent_graph_idx = torch.tensor([mol_idx], dtype = torch.long)

                if hasattr(mol, "global_idx"):
                    sg.parent_global_idx = mol.global_idx.clone()
                if hasattr(mol, "split_idx"):
                    sg.parent_split_idx  = mol.split_idx.clone()
                if hasattr(mol, "smiles"):
                    sg.smiles = mol.smiles

                subgraphs.append(sg)

        data, slices = self.collate(subgraphs)
        os.makedirs(self.processed_dir, exist_ok = True)
        torch.save((data, slices), self.processed_paths[0])

    def list_subgraphs_of_parent(self, parent_idx):
        mask = (self.data.parent_graph_idx.view(-1) == parent_idx)
        return mask.nonzero(as_tuple=False).view(-1).tolist()