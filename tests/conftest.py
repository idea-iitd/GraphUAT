"""Shared fixtures: a small synthetic graph, so unit tests need no downloaded data."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

from gpn.utils.config import ModelConfiguration


NUM_NODES, NUM_FEATURES, NUM_CLASSES = 60, 12, 3


def make_graph(seed: int = 0) -> Data:
    generator = torch.Generator().manual_seed(seed)
    y = torch.arange(NUM_NODES) % NUM_CLASSES
    x = torch.rand(NUM_NODES, NUM_FEATURES, generator=generator)
    x[torch.arange(NUM_NODES), y] += 2.0
    x = x / x.sum(dim=1, keepdim=True)

    source = torch.randint(0, NUM_NODES, (200,), generator=generator)
    target = torch.randint(0, NUM_NODES, (200,), generator=generator)
    keep = source != target
    edge_index = torch.stack([source[keep], target[keep]])
    edge_index = torch.unique(torch.cat([edge_index, edge_index.flip(0)], dim=1), dim=1)

    order = torch.randperm(NUM_NODES, generator=generator)
    masks = {name: torch.zeros(NUM_NODES, dtype=torch.bool) for name in ('train', 'val', 'test')}
    masks['train'][order[:30]] = True
    masks['val'][order[30:45]] = True
    masks['test'][order[45:]] = True

    return Data(x=x, y=y, edge_index=edge_index, train_mask=masks['train'],
                val_mask=masks['val'], test_mask=masks['test'])


def make_teacher_soft(seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.softmax(2.0 * torch.randn(NUM_NODES, NUM_CLASSES, generator=generator), dim=-1)


def gpn_params(cache_path, **overrides) -> ModelConfiguration:
    values = dict(
        model_name='GPN', seed=1, init_no=1, num_classes=NUM_CLASSES, dim_features=NUM_FEATURES,
        dim_hidden=8, dropout_prob=0.0, num_layers=2, K=2, alpha_teleport=0.1, add_self_loops=True,
        radial_layers=2, maf_layers=0, gaussian_layers=0, dim_latent=4,
        alpha_evidence_scale='latent-new', flow_weight_decay=0.0, use_batched_flow=True,
        pre_train_mode='flow', loss_reduction='sum', distill_teacher_path=str(cache_path),
    )
    values.update(overrides)
    return ModelConfiguration(**values)


class TinyTeacher(nn.Module):
    """A 2-layer GCN with the teacher's interface: ``teacher(data).soft``."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.convs = nn.ModuleList([GCNConv(NUM_FEATURES, 8), GCNConv(8, NUM_CLASSES)])

    def forward(self, data):
        h = self.convs[1](torch.relu(self.convs[0](data.x, data.edge_index)), data.edge_index)
        return SimpleNamespace(soft=torch.softmax(h, dim=-1))


@pytest.fixture
def graph() -> Data:
    return make_graph()


@pytest.fixture
def teacher_cache(tmp_path):
    path = tmp_path / 'teacher_soft.pt'
    torch.save({'teacher_soft': make_teacher_soft(), 'num_mp_layers': 2, 'meta': {}}, path)
    return path
