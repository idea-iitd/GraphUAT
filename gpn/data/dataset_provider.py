import copy
import torch
import torch_geometric.data as td
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import ToSparseTensor


class InMemoryDatasetProvider(td.InMemoryDataset):
    """InMemoryDatasetProvider

    Wrapper for a torch_geometric dataset which makes it compatible to our pipeline.
    """

    def __init__(self, dataset):
        super().__init__()

        self.data_list = list(dataset)
        self._num_classes = dataset.num_classes
        self._num_features = dataset.num_features
        self._to_sparse = ToSparseTensor(
            remove_edge_index=True,
            fill_cache=True)

    @property
    def num_classes(self):
        return self._num_classes

    def set_num_classes(self, n_c):
        self._num_classes = n_c

    @property
    def num_features(self):
        return self._num_features

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index):
        return self.data_list[index]

    def loader(self, batch_size=1, shuffle=False):
        return DataLoader(self, batch_size=batch_size, shuffle=shuffle)

    def clone(self, shallow=False):
        self_clone = copy.copy(self)
        if not shallow:
            self_clone.data_list = [d.clone() for d in self.data_list]

        return self_clone

    def to(self, device, **kwargs):
        for i, l in enumerate(self.data_list):
            self.data_list[i] = l.to(device, **kwargs)

        return self

    def to_sparse(self):
        for i, l in enumerate(self.data_list):
            self.data_list[i] = self._to_sparse(l)

        return self
