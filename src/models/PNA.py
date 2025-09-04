"""
PNA.py
Principal Neighbourhood Aggregation model.
Model encodes graph using PNA message passing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import PNAConv, global_add_pool, global_mean_pool
from torch_geometric.nn.norm import GraphNorm
from .BondEncoder import BondEncoder


class PNA(nn.Module):
    def __init__(self,
        in_dim,
        hid_dim = 64,
        num_layers = 4,
        mlp_dropout = 0.2,
        aggregators = ('sum', 'mean', 'min', 'max', 'var', 'std'),
        scalers = ('identity', 'amplification', 'attenuation',  ' linear', 'inverse_linear'),
        deg = None,
        towers = 4,
        norm_type = "batch",
        residual_type = "post",
        pooling_type = "add",
        use_post_norm = False,
        post_norm_type = "layer",
        bond_encoding = "type_only",
        num_bond_types = 4,
        num_bond_dirs = 3,
    ):
        super().__init__()
        if deg is None:
            raise Exception('PNA needs the degree histogram.') 
        assert norm_type in {"batch", "graph"}
        assert residual_type in {"post", "pre"}
        assert pooling_type in {"add", "mean"}
        assert post_norm_type in {"layer", "batch"}

        self.bond_encoder = BondEncoder(
            emb_dim = hid_dim,
            num_bond_types = num_bond_types,
            num_bond_dirs = num_bond_dirs,
            use_bond_dir = (bond_encoding == "type_dir"),
        )
        
        self.input_proj = nn.Linear(in_dim, hid_dim)
        
        self.residual_type = residual_type
        self.pooling_type = pooling_type
        self.dropout_p = mlp_dropout

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                PNAConv(
                    in_channels = hid_dim,
                    out_channels = hid_dim,
                    aggregators = list(aggregators),
                    scalers = list(scalers),
                    deg = deg,
                    edge_dim = hid_dim,
                    towers = towers,
                    pre_layers = 2,
                    post_layers = 2,
                    divide_input = True,
                )
            )
            if norm_type == "batch":
                self.norms.append(nn.BatchNorm1d(hid_dim))
            else:
                self.norms.append(GraphNorm(hid_dim))

        self.jk_proj = nn.Linear(hid_dim * num_layers, hid_dim)
        if use_post_norm:
            self.post_norm = nn.LayerNorm(hid_dim) if post_norm_type == "layer" else nn.BatchNorm1d(hid_dim)
        else:
            self.post_norm = nn.Identity()

        self.lin = nn.Linear(hid_dim, 1)

        self.hid_dim = hid_dim
        self.num_layers = num_layers

    def _pool(self, x, batch):
        return global_add_pool(x, batch) if self.pooling_type == "add" else global_mean_pool(x, batch)

    def embed(self, data):
        x = self.input_proj(data.x.float())
        e = self.bond_encoder(data.edge_attr)

        hs = []
        for conv, norm in zip(self.convs, self.norms):
            if self.residual_type == "pre":
                # preactivation res
                h_res = x
                h = norm(x)
                h = F.relu(h)
                h = conv(h, data.edge_index, e)
                x = h_res + h
                x = F.dropout(x, p = self.dropout_p, training = self.training)
            else:
                # postactivation res
                h_res = x
                x = conv(x, data.edge_index, e)
                x = norm(x)
                x = F.relu(x + h_res)
                x = F.dropout(x, p = self.dropout_p, training = self.training)
            hs.append(x)

        x = torch.cat(hs, dim = 1) # jupping knowledge
        x = F.relu(self.jk_proj(x))
        x = self.post_norm(x)
        return self._pool(x, data.batch)

    def forward(self, data):
        return self.lin(self.embed(data)).squeeze(-1)

    @staticmethod
    def name():
        return "PNA"