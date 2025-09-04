"""
EsolEgo.py
Extracts the rooted ego subgraphs from the base dataset provided - Esol
"""

import os

import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.utils import k_hop_subgraph
from rdkit import RDLogger
import tqdm

RDLogger.DisableLog('rdApp.warning')
RDLogger.DisableLog('rdApp.error')


class EsolEgoDataset(InMemoryDataset):
    def __init__(self, base_ds, k = 2, transform = None, pre_transform = None, split_seed = 0):
        self.base_ds = base_ds
        self.k = k
        self.split_seed = split_seed

        split_name = getattr(base_ds, "split", "full")
        dsname = getattr(base_ds.base_ds, 'name', 'dataset')
        self.root  = os.path.join(os.path.dirname(__file__), f"processed_{dsname.lower()}_ego", split_name)

        super().__init__(self.root, transform, pre_transform)

        self.data, self.slices = torch.load(self.processed_paths[0], mmap = True, weights_only = False)

    @property
    def processed_file_names(self):
        dsname = getattr(self.base_ds.base_ds, 'name', 'dataset')
        split = getattr(self.base_ds, 'split', 'full')
        return [f"{dsname.lower()}_{self.k}hop_{split}_seed{self.split_seed}.pt"]

    def process(self):
        subgraphs = []
        for mol_idx, mol in tqdm.tqdm(enumerate(self.base_ds), total = len(self.base_ds), desc = f"Extracting {self.k}-hop ego-nets ({getattr(self.base_ds,'split','full')})"):

            gid = mol.graph_id
            num_nodes = mol.num_nodes

            for root_atom in range(num_nodes):
                subset, edge_index_sub, mapping, edge_mask = k_hop_subgraph(
                    root_atom,
                    self.k,
                    mol.edge_index,
                    relabel_nodes = True,
                    num_nodes = num_nodes
                )

                edge_attr_sub = None
                if getattr(mol, "edge_attr", None) is not None:
                    edge_attr_sub = mol.edge_attr[edge_mask]

                sg = Data(
                    x = mol.x[subset],
                    edge_index = edge_index_sub,
                    edge_attr = edge_attr_sub,
                    y = mol.y.clone()
                )

                sg.graph_id = gid
                sg.root_atom_idx = torch.tensor([root_atom])
                sg.root_index = torch.tensor([mapping])
                sg.sub_to_parent_node = torch.tensor(subset, dtype=torch.long)
                sg.parent_graph_idx = torch.tensor([mol_idx], dtype=torch.long)

                subgraphs.append(sg)

        data, slices = self.collate(subgraphs)
        os.makedirs(self.processed_dir, exist_ok=True)
        torch.save((data, slices), self.processed_paths[0])

    def list_subgraphs_of_parent(self, parent_idx):
        mask = (self.data.parent_graph_idx.view(-1) == parent_idx)
        return mask.nonzero(as_tuple=False).view(-1).tolist()