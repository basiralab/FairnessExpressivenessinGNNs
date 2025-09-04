"""
SubgraphGNN.py
Hierarchical model.
Model performs:
- encode k-hop rooted subgraphs
- pool per subgraph
- scatter pooled features to the root nodes in the base graph
- run a full-graph GINE (then graph readout)
Can switch between sum pooling and injective pooling to satisfy assumtions to reach <=3-WL.
Can optionally use centroid embeddings from the paper "From Stars To Subgraphs".
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool, GraphNorm
from .BondEncoder import BondEncoder

class InjectivePool(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim = None, dropout = 0.0):
        super().__init__()
        out_dim = out_dim if out_dim is not None else hid_dim
        self.phi = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(inplace = True),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(inplace = True),
        )
        self.rho = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(inplace = True),
            nn.Dropout(dropout),
            nn.Linear(hid_dim, out_dim),
        )

    def forward(self, x, batch):
        z = self.phi(x)
        s = global_add_pool(z, batch)
        return self.rho(s)


class SubgraphLayer(nn.Module):
    def __init__(self, hid_dim, bond_encoder, dropout = 0.3):
        # no in or out dims as subgraph layers are used only as hidden layers in our use case
        super().__init__()
        self.bond_encoder = bond_encoder
        mlp = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.gine = GINEConv(mlp, edge_dim = hid_dim, train_eps = True)
        self.graph_norm = GraphNorm(hid_dim)

    def forward(self, x, edge_index, edge_attr):
        e = self.bond_encoder(edge_attr)
        x = self.gine(x, edge_index, e)
        x = self.graph_norm(x)
        return x


class SubgraphGNN(nn.Module):
    def __init__(
        self,
        in_dim,
        hid_dim,
        num_layers = 3,
        dropout = 0.0,
        sub_pool_type = "add",
        graph_pool_type = "add",
        use_centroid_fusion = False,
        bond_encoding = "type_only",
        num_bond_types = 4,
        num_bond_dirs = 3,
    ):
        super().__init__()
        assert sub_pool_type in {"add", "injective"}
        assert graph_pool_type in {"add", "injective"}

        self.bond_encoder = BondEncoder(
            emb_dim = hid_dim,
            num_bond_types = num_bond_types,
            num_bond_dirs = num_bond_dirs,
            use_bond_dir = (bond_encoding == "type_dir"),
        )

        self.input_proj = nn.Linear(in_dim, hid_dim)

        self.sub_layers = nn.ModuleList([
            SubgraphLayer(hid_dim, self.bond_encoder, dropout)
            for _ in range(num_layers)
        ])

        self.sub_pool_type = sub_pool_type
        self.sub_injective_pool = None
        if sub_pool_type == "injective":
            self.sub_injective_pool = InjectivePool(hid_dim, hid_dim, hid_dim, dropout)

        self.use_centroid_fusion = use_centroid_fusion
        self.fuse = None
        if use_centroid_fusion:
            self.fuse = nn.Sequential(
                nn.Linear(2 * hid_dim, hid_dim),
                nn.ReLU(inplace = True),
                nn.Dropout(dropout),
            )

        self.graph_layer = SubgraphLayer(hid_dim, self.bond_encoder, dropout)
        self.graph_norm_full = GraphNorm(hid_dim)

        self.graph_pool_type = graph_pool_type
        self.readout_injective_pool = None
        if graph_pool_type == "injective":
            self.readout_injective_pool = InjectivePool(hid_dim, hid_dim, hid_dim, dropout)

        self.lin = nn.Linear(hid_dim, 1)

        self.hid_dim = hid_dim
        self.num_layers = num_layers

    def _subgraph_pool(self, x_sub, sub_batch):
        if self.sub_pool_type == "injective":
            return self.sub_injective_pool(x_sub, sub_batch.batch)
        return global_add_pool(x_sub, sub_batch.batch)

    def _graph_pool(self, h, base_batch):
        if self.graph_pool_type == "injective":
            return self.readout_injective_pool(h, base_batch.batch)
        return global_add_pool(h, base_batch.batch)

    def embed(self, base_batch, sub_batch) -> torch.Tensor:
        # encode nodes inside each rooted subgraph
        x_sub0 = self.input_proj(sub_batch.x.float())
        x_sub = x_sub0
        for layer in self.sub_layers:
            res = x_sub
            x_sub = layer(x_sub, sub_batch.edge_index, sub_batch.edge_attr)
            x_sub = F.relu(x_sub + res)
        x_sub = x_sub + x_sub0

        # pool per subgraph
        sub_repr = self._subgraph_pool(x_sub, sub_batch)

        if self.use_centroid_fusion:
            if not (hasattr(sub_batch, "ptr") and hasattr(sub_batch, "root_index")):
                raise AttributeError("Centroid fusion requires sub_batch.ptr and sub_batch.root_index.")
            ptr = sub_batch.ptr.to(x_sub.device)
            rloc = sub_batch.root_index.to(x_sub.device)
            rflat = ptr[:-1] + rloc
            centroid = x_sub[rflat]
            fused_sub = self.fuse(torch.cat([centroid, sub_repr], dim = -1))
        else:
            fused_sub = sub_repr

        # scatter pooled/fused subgraph encodings back to roots in base graph
        base_feat = self.input_proj(base_batch.x.float()).clone()
        parent = sub_batch.parent_batch_idx.view(-1).to(x_sub.device)
        local = sub_batch.root_atom_idx.view(-1).to(x_sub.device)
        bptr = base_batch.ptr.to(x_sub.device)
        bflat = bptr[parent] + local
        base_feat[bflat] = fused_sub

        # final message passing over the full graph
        h_graph = self.graph_layer(base_feat, base_batch.edge_index, base_batch.edge_attr)
        h_graph = F.relu(h_graph + base_feat)
        h_graph = self.graph_norm_full(h_graph)
        h = F.relu(h_graph + base_feat)

        return self._graph_pool(h, base_batch)
    
    def forward(self, base_batch, sub_batch):
        return self.lin(self.embed(base_batch, sub_batch)).view(-1)

    @staticmethod
    def name():
        return "SubgraphGNN"
