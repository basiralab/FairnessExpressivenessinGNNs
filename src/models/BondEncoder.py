"""
BondEncoder.py
Encodes the edge attributes of our data.
"""

import torch
import torch.nn as nn

class BondEncoder(nn.Module):
    def __init__(
        self,
        emb_dim,
        num_bond_types = 4,
        num_bond_dirs = 3,
        use_bond_dir = False
    ):
        super().__init__()
        self.use_bond_dir = use_bond_dir
        self.bond_type = nn.Embedding(num_bond_types, emb_dim)
        nn.init.xavier_uniform_(self.bond_type.weight)

        self.bond_dir = nn.Embedding(num_bond_dirs, emb_dim)
        nn.init.xavier_uniform_(self.bond_dir.weight)

    def forward(self, edge_attr):
        if edge_attr.dtype in (torch.int32, torch.int64, torch.long):
            type_idx = edge_attr[:, 0].long()
            if self.use_bond_dir and edge_attr.size(1) > 1:
                dir_idx = edge_attr[:, 1].long()
                return self.bond_type(type_idx) + self.bond_dir(dir_idx)
            return self.bond_type(type_idx)

        type_idx = edge_attr.argmax(dim = 1).long()
        return self.bond_type(type_idx)
