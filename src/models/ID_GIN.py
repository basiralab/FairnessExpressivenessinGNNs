"""
ID_GIN.py
Identity Aware GNN.
Simplified version of the proposed architecture.
For example, we don't run the hirearchical model, we run the fast version.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool
from .BondEncoder import BondEncoder


class ID_GIN(nn.Module):
    def __init__(
        self,
        in_dim,
        hid_dim,
        num_layers = 3,
        id_dim = 16,
        max_nodes = 100,
        dropout = 0.5,
        bond_encoding = "type_only",
        num_bond_types = 4,
        num_bond_dirs = 3,
    ):
        super().__init__()
        
        self.bond_encoder = BondEncoder(
            emb_dim=hid_dim,
            num_bond_types = num_bond_types,
            num_bond_dirs = num_bond_dirs,
            use_bond_dir = (bond_encoding == "type_dir"),
        )

        self.id_embed = nn.Embedding(max_nodes, id_dim)
        
        self.input_proj = nn.Linear(in_dim + id_dim, hid_dim)
        
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hid_dim, hid_dim * 2),
                nn.BatchNorm1d(hid_dim * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hid_dim * 2, hid_dim),
                nn.BatchNorm1d(hid_dim)
            )
            self.convs.append(GINEConv(mlp, edge_dim=hid_dim, train_eps=True))
        
        self.jk_proj = nn.Linear(hid_dim * num_layers, hid_dim)
        self.lin = nn.Linear(hid_dim, 1)

    def embed(self, data):
        x, edge_index, batch, edge_attr = data.x.float(), data.edge_index, data.batch, data.edge_attr

        ids = torch.cat([
            torch.arange(cnt, device=x.device)
            for cnt in torch.bincount(batch)
        ], dim = 0)
        id_feats = self.id_embed(ids)

        h = torch.cat([x, id_feats], dim = -1)
        h = self.input_proj(h)

        edge_attr = self.bond_encoder(edge_attr)

        layer_outs = []
        
        for conv in self.convs:
            residual = h
            h = conv(h, edge_index, edge_attr)
            h = F.relu(h + residual)
            layer_outs.append(h)
        
        h = torch.cat(layer_outs, dim=1)
        h = F.relu(self.jk_proj(h))
        
        return global_add_pool(h, batch)

    
    def forward(self, data):
        emb = self.embed(data)
        out = self.lin(emb).squeeze(-1)
        return out

    @staticmethod
    def name():
        return 'ID_GIN'
