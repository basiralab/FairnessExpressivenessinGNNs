"""
GIN.py
Graph Isomorphic Network.
Generic implementation of GIN using torch_geometric.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool
from .BondEncoder import BondEncoder

class GIN(nn.Module):
    def __init__(
        self,
        in_dim,
        hid_dim = 64,
        num_layers = 4,
        mlp_dropout = 0.2,
        readout = "last",
        residual = False,
        bond_encoding = "type_only",
        num_bond_types = 4,
        num_bond_dirs = 3,
    ):
        super().__init__()
        assert readout in {"last", "jk"}
        self.readout = readout
        self.residual = residual

        assert bond_encoding in {"type_only", "type_dir"}

        self.bond_encoder = BondEncoder(
            emb_dim=hid_dim,
            num_bond_types = num_bond_types,
            num_bond_dirs = num_bond_dirs,
            use_bond_dir = (bond_encoding == "type_dir"),
        )
        self.input_proj = nn.Linear(in_dim, hid_dim)

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hid_dim, hid_dim * 2),
                nn.BatchNorm1d(hid_dim * 2),
                nn.ReLU(),
                nn.Dropout(mlp_dropout),
                nn.Linear(hid_dim * 2, hid_dim),
                nn.BatchNorm1d(hid_dim),
            )
            self.convs.append(GINEConv(mlp, edge_dim=hid_dim, train_eps=True))

        self.jk_proj = nn.Linear(hid_dim * num_layers, hid_dim)
        self.lin = nn.Linear(hid_dim, 1)

        self.hid_dim = hid_dim
        self.num_layers = num_layers

    def embed(self, data):
        x = self.input_proj(data.x.float())
        edge_attr = self.bond_encoder(data.edge_attr)

        if self.readout == "last":
            for conv in self.convs[:-1]:
                x_new = conv(x, data.edge_index, edge_attr)
                x = F.relu(x_new if not self.residual else (x_new + x))
            x = self.convs[-1](x, data.edge_index, edge_attr)
            x = global_add_pool(x, data.batch)
            return x
        else:
            hs = []
            for conv in self.convs:
                h_res = x
                x = conv(x, data.edge_index, edge_attr)
                x = F.relu(x if not self.residual else (x + h_res))
                hs.append(x)
            x = torch.cat(hs, dim=1)
            x = F.relu(self.jk_proj(x))
            return global_add_pool(x, data.batch)

    def forward(self, data):
        return self.lin(self.embed(data)).squeeze(-1)

    @staticmethod
    def name():
        return "GIN"
