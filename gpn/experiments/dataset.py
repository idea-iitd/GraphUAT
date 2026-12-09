from gpn.data import DatasetManager, InMemoryDatasetProvider
from gpn.utils import DataConfiguration


class ExperimentDataset:
    """wrapper for the dataset used in an experiment

    The random split is drawn from numpy's global RNG, once per ``split_no``, so callers
    must call ``set_seed`` first for the split to be reproducible.
    """

    def __init__(self, data_cfg: DataConfiguration, to_sparse: bool = False):
        self.data_cfg = data_cfg

        for _ in range(data_cfg.split_no):
            dataset = DatasetManager(**data_cfg.to_dict())

        default_dataset = InMemoryDatasetProvider(dataset)

        self.dim_features = default_dataset.num_features
        self.num_classes = default_dataset.num_classes

        self.train_dataset = default_dataset
        self.train_val_dataset = default_dataset
        self.val_dataset = default_dataset
        self.warmup_dataset = default_dataset

        self.to_sparse = to_sparse
        self.splits = ('train', 'test', 'val', 'all')

        if to_sparse:
            self.train_dataset.to_sparse()

        self.train_loader = self.train_dataset.loader()
        self.train_val_loader = self.train_val_dataset.loader()
        self.val_loader = self.val_dataset.loader()
        self.warmup_loader = self.warmup_dataset.loader()
