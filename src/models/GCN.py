"""
GCN.py
Graph Convolution Network.
Generic implementation of GCN using torch_geometric.
"""

import torch.nn as nn
from torch_geometric.nn import GCNConv, global_add_pool
import torch.nn.functional as F
from models.BondEncoder import BondEncoder

class GCN(nn.Module):
    def __init__(
        self,
        in_dim,
        hid_dim = 64,
        num_layers = 3,
        bond_encoding = "type_only",
        num_bond_types = 4,
        num_bond_dirs = 3,
    ):
        super().__init__()
        self.bond_encoder = BondEncoder(
            emb_dim = hid_dim,
            num_bond_types = num_bond_types,
            num_bond_dirs = num_bond_dirs,
            use_bond_dir = (bond_encoding == "type_dir"),
        )
        self.weight_mlp = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, 1),
            nn.Sigmoid(),
        )

        self.input_lin = nn.Linear(in_dim, hid_dim)

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(hid_dim, hid_dim))
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hid_dim, hid_dim))
        self.convs.append(GCNConv(hid_dim, hid_dim))
        self.lin = nn.Linear(hid_dim, 1)

    def embed(self, data):
        x, edge_index, batch, edge_attr = data.x.float(), data.edge_index, data.batch, data.edge_attr

        x = self.input_lin(x)
        e_emb = self.bond_encoder(edge_attr)
        edge_weight = self.weight_mlp(e_emb).squeeze(-1)

        for conv in self.convs[:-1]:
            x = F.relu(conv(x, data.edge_index, edge_weight=edge_weight))

        x = self.convs[-1](x, edge_index, edge_weight=edge_weight)
        x = global_add_pool(x, batch)
        return x
    
    def forward(self, data):
        emb = self.embed(data)
        out = self.lin(emb).squeeze(-1)
        return out

    @staticmethod
    def name():
        return 'GCN'