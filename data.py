"""Load and batch PF and OPF samples that share a grid topology."""

import os
from pathlib import Path
import tempfile

import mat73
import numpy as np
import scipy.io
import torch
from torch_geometric.data import Batch, Data, InMemoryDataset


DEFAULT_SEED = 2026
GRIDS = ("ieee24", "ieee39", "ieee118", "uk")


def split_indices(size, seed):
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed))
    train_end = int(0.85 * size)
    val_end = train_end + int(0.05 * size)
    return order[:train_end], order[train_end:val_end], order[val_end:]


class PowerGrid(InMemoryDataset):
    def __init__(self, root, grid, task, seed=DEFAULT_SEED):
        if grid not in GRIDS:
            raise ValueError(grid)
        if task not in ("node", "nodeopf4"):
            raise ValueError(task)
        self.name, self.task, self.seed = grid, task, seed
        super().__init__(str(root))
        self.data, self.slices = torch.load(
            self.processed_paths[0], weights_only=False, map_location="cpu"
        )

    @property
    def raw_dir(self):
        return str(Path(self.root) / self.name / "raw")

    @property
    def raw_file_names(self):
        if self.task == "node":
            return ["X.mat", "Y_polar.mat", "edge_index.mat", "edge_attr.mat"]
        return [
            "Xopf.mat",
            "Y_polar_opf.mat",
            "edge_index_opf.mat",
            "edge_attr_opf.mat",
        ]

    @property
    def processed_dir(self):
        return str(
            Path(self.root)
            / self.name
            / f"processed_{self.task}_train85_val5_test10_seed{self.seed}"
        )

    @property
    def processed_file_names(self):
        return ["data.pt"]

    def download(self):
        raise FileNotFoundError(f"Missing input files under {self.raw_dir}. See README.md")

    def process(self):
        pf = self.task == "node"
        xp, yp, ip, ep = self.raw_paths
        x = torch.as_tensor(
            np.asarray(mat73.loadmat(xp)["Xpf" if pf else "X"]), dtype=torch.float32
        )
        y = torch.as_tensor(
            np.asarray(mat73.loadmat(yp)["Y_polarpf" if pf else "Y_polar"]),
            dtype=torch.float32,
        )
        if not pf:
            x[:, :, 2] = 0
        if x.shape != y.shape or x.ndim != 3 or x.shape[2] != 4:
            raise ValueError((x.shape, y.shape))
        n, nodes, _ = x.shape
        idx = (
            torch.as_tensor(scipy.io.loadmat(ip)["edge_index"], dtype=torch.long).t().contiguous()
            - 1
        )
        attr = torch.as_tensor(scipy.io.loadmat(ep)["edge_attr"], dtype=torch.float32)
        train, _, _ = split_indices(n, self.seed)
        sx = x[train].abs().amax((0, 1)).clamp_min(1e-9)
        sy = y[train].abs().amax((0, 1)).clamp_min(1e-9)
        data = Data(
            x=(x / sx).reshape(-1, 4),
            y=(y / sy).reshape(-1, 4),
            mask=(y != 0).reshape(-1, 4),
            edge_index=idx.repeat(1, n),
            edge_attr=torch.nn.functional.normalize(attr, dim=0).repeat(n, 1),
            edge_scale=torch.norm(attr, p=2, dim=0).repeat(n),
            maxs=sy.repeat(n),
            maxsX=sx.repeat(n),
        )
        offsets = torch.arange(n + 1)
        sizes = dict(
            x=nodes,
            y=nodes,
            mask=nodes,
            edge_index=idx.shape[1],
            edge_attr=idx.shape[1],
            edge_scale=2,
            maxs=4,
            maxsX=4,
        )
        slices = {key: offsets * width for key, width in sizes.items()}
        with tempfile.NamedTemporaryFile(dir=self.processed_dir, suffix=".pt") as f:
            torch.save((data, slices), f)
            f.flush()
            os.link(f.name, self.processed_paths[0])


class FixedGridCollater:
    def __init__(self, dataset):
        self.count = len(dataset)
        first = dataset[0]
        self.nodes = first.num_nodes
        self.edge_index = first.edge_index
        self.edge_attr = first.edge_attr
        edges = first.edge_index.size(1)
        data = dataset._data
        assert torch.all(dataset.slices["x"].diff() == self.nodes)
        assert torch.all(dataset.slices["edge_index"].diff() == edges)
        assert torch.equal(
            data.edge_index.view(2, self.count, edges),
            first.edge_index[:, None, :].expand(2, self.count, edges),
        )
        assert torch.equal(
            data.edge_attr.view(self.count, *first.edge_attr.shape),
            first.edge_attr[None].expand(self.count, *first.edge_attr.shape),
        )
        self.fields = {}
        for key in first.keys():
            if key in ("edge_index", "edge_attr"):
                continue
            value = first[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError((key, type(value)))
            self.fields[key] = (data[key].reshape(self.count, *value.shape), value.shape)
        self.static = {}

    def __call__(self, graph_ids):
        ids = torch.as_tensor(graph_ids, dtype=torch.long)
        count = len(graph_ids)
        result = Batch()
        for key, (values, shape) in self.fields.items():
            selected = values.index_select(0, ids)
            result[key] = selected.reshape((-1,) + tuple(shape[1:])) if shape else selected
        if count not in self.static:
            offsets = torch.arange(count, dtype=torch.long) * self.nodes
            self.static[count] = {
                "edge_index": (self.edge_index[:, None, :] + offsets[None, :, None]).reshape(
                    2, -1
                ),
                "edge_attr": self.edge_attr.repeat(count, 1),
                "batch": torch.arange(count, dtype=torch.long).repeat_interleave(self.nodes),
                "ptr": torch.arange(count + 1, dtype=torch.long) * self.nodes,
            }
        for key, value in self.static[count].items():
            result[key] = value
        result._num_graphs = count
        return result
