"""
LipophilicityJointDataset.py
Will crease a joint dataset for the rooted ego subgraphs and the original graphs.
This is created to easily access the subgaphs of a graph and to map the subgraphs back to the original nodes of the graph
"""

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch


class LipoJointDataset(Dataset):
    def __init__(self, base_ds, ego_ds):
        self.base_ds = base_ds
        self.ego_ds = ego_ds

        pm = ego_ds.data.parent_graph_idx.view(-1).tolist()
        self.parent_to_sub = [[] for _ in range(len(base_ds))]
        for sg_id, parent in enumerate(pm):
            self.parent_to_sub[parent].append(sg_id)

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        base = self.base_ds[idx]
        subs = [self.ego_ds[sg_id] for sg_id in self.parent_to_sub[idx] ]
        return base, subs


def joint_collate(batch):
    bases, sublists = zip(*batch)

    base_batch = Batch.from_data_list(bases)

    flat_subs, parent_pos, root_atoms, root_indices = [], [], [], []
    for bpos, subs in enumerate(sublists):
        for sg in subs:
            flat_subs.append(sg)
            parent_pos .append(bpos)
            root_atoms.append(int(sg.root_atom_idx))
            root_indices.append(int(sg.root_index))

    ego_batch = Batch.from_data_list(flat_subs)
    ego_batch.parent_batch_idx = torch.tensor(parent_pos,  dtype=torch.long)
    ego_batch.root_atom_idx = torch.tensor(root_atoms, dtype=torch.long)
    ego_batch.root_index = torch.tensor(root_indices, dtype=torch.long)
    return base_batch, ego_batch
