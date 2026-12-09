import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import dropout_adj
from gpn.utils import ModelConfiguration
from gpn.layers import GCNConv
from .model import Model


class GCN(Model):
    """GCN model with ``num_layers`` message-passing layers (default 2)."""

    def __init__(self, params: ModelConfiguration):
        super().__init__(params)

        num_mp = self.params.num_layers if self.params.num_layers is not None else 2
        if num_mp < 1:
            raise ValueError('GCN num_layers must be >= 1')

        self.num_mp_layers = num_mp
        convs = []
        if num_mp == 1:
            convs.append(
                GCNConv(
                    self.params.dim_features,
                    self.params.num_classes,
                    cached=False,
                    add_self_loops=True,
                    normalization='sym'))
        else:
            convs.append(
                GCNConv(
                    self.params.dim_features,
                    self.params.dim_hidden,
                    cached=False,
                    add_self_loops=True,
                    normalization='sym'))
            for _ in range(num_mp - 2):
                convs.append(
                    GCNConv(
                        self.params.dim_hidden,
                        self.params.dim_hidden,
                        cached=False,
                        add_self_loops=True,
                        normalization='sym'))
            convs.append(
                GCNConv(
                    self.params.dim_hidden,
                    self.params.num_classes,
                    cached=False,
                    add_self_loops=True,
                    normalization='sym'))

        self.convs = nn.ModuleList(convs)

        activation = []
        activation.append(nn.ReLU())
        activation.append(nn.Dropout(p=self.params.dropout_prob))
        self.activation = nn.Sequential(*activation)

    def forward_impl(self, data: Data) -> Tensor:
        if data.edge_index is not None:
            edge_index = data.edge_index
            if self.params.dropout_prob_adj > 0:
                edge_index, _ = dropout_adj(
                    edge_index, p=self.params.dropout_prob_adj,
                    force_undirected=False, training=self.training)
        else:
            edge_index = data.adj_t

        x = data.x
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = self.activation(x)
        return x
