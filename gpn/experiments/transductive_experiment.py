import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'

from typing import Dict, Any
import pyblaze.nn as xnn
from pyblaze.nn.engine._history import History
from pyblaze.utils.torch import gpu_device

import gpn.nn as unn
from gpn.models import create_model
from gpn.utils import set_seed, ModelNotFoundError
from gpn.nn import TransductiveGraphEngine
from gpn.nn import get_callbacks_from_config
from gpn.utils import RunConfiguration, DataConfiguration
from gpn.utils import ModelConfiguration, TrainingConfiguration
from .dataset import ExperimentDataset


class TransductiveExperiment:
    """trains or loads one model on one dataset split and evaluates it"""

    def __init__(
            self,
            run_cfg: RunConfiguration,
            data_cfg: DataConfiguration,
            model_cfg: ModelConfiguration,
            train_cfg: TrainingConfiguration):

        self.run_cfg = run_cfg
        self.model_cfg = model_cfg
        self.data_cfg = data_cfg
        self.train_cfg = train_cfg

        self.model = None
        self.dataset = None

        self.metrics = [
            'accuracy',
            'ce',
            *(['ce_teacher'] if model_cfg.model_name == 'GPN' else []),
            'avg_feature_total_uncertainty',
            'avg_feature_aleatoric_uncertainty',
            'avg_feature_epistemic_uncertainty',
            'avg_network_total_uncertainty',
            'avg_network_aleatoric_uncertainty',
            'avg_network_epistemic_uncertainty',
            'average_entropy'
        ]

        # the seed also determines the random split
        set_seed(self.model_cfg.seed)
        self.dataset = ExperimentDataset(data_cfg, to_sparse=data_cfg.to_sparse)
        self.model_cfg.set_values(
            dim_features=self.dataset.dim_features,
            num_classes=self.dataset.num_classes
        )
        self.setup_model()
        self.setup_engine()

    def setup_engine(self) -> None:
        self.engine = TransductiveGraphEngine(self.model, splits=self.dataset.splits)

    def setup_model(self) -> None:
        model = create_model(self.model_cfg)
        model.create_storage(self.run_cfg, self.data_cfg, self.model_cfg, self.train_cfg)

        try:
            # if it is possible to load model: skip training
            model.load_from_storage()
            self.run_cfg.set_values(job='evaluate', save_model=False)
            model.set_expects_training(False)

        except ModelNotFoundError:
            # upstream evaluated an untrained model here without any warning
            if self.run_cfg.job == 'evaluate':
                raise
            model.prepare_for_training(self.dataset.train_dataset[0])

        self.model = model
        self.model.validate_data(self.dataset.train_dataset[0], self.data_cfg)

    def evaluate(self) -> Dict[str, Any]:
        metrics = unn.get_metrics(self.metrics)
        eval_res = self.engine.evaluate(data=self.dataset.val_loader, metrics=metrics, gpu=self.run_cfg.gpu)
        results = {f'test_{k}': v for k, v in eval_res['test'].items()}
        results = {**results, **{f'val_{k}': v for k, v in eval_res['val'].items()}}

        if 'all' in eval_res:
            results = {**results, **{f'all_{k}': v for k, v in eval_res['all'].items()}}

        return results

    def train(self) -> History:
        if not self.model.expects_training():
            return None

        callbacks = []
        warmup_callbacks = []

        if self.run_cfg.log:
            batch_progress_logger = xnn.callbacks.BatchProgressLogger()
            callbacks.append(batch_progress_logger)
            warmup_callbacks.append(batch_progress_logger)

        metrics = unn.get_metrics(self.metrics)

        callbacks.extend(get_callbacks_from_config(self.train_cfg))

        # move training datasets to gpu before training
        gpu = self.engine._gpu_descriptor(self.run_cfg.gpu)
        device = gpu_device(gpu[0] if isinstance(gpu, list) else gpu)

        self.dataset.train_dataset.to(device)
        self.dataset.train_val_dataset.to(device)
        self.dataset.warmup_dataset.to(device)

        # warmup training
        warmup_epochs = 0 if self.train_cfg.warmup_epochs is None else self.train_cfg.warmup_epochs
        if warmup_epochs > 0:
            optimizer = self.model.get_warmup_optimizer(self.train_cfg.lr, self.train_cfg.weight_decay)

            self.engine.model.set_warming_up(True)
            _ = self.engine.train(
                train_data=self.dataset.warmup_loader,
                val_data=self.dataset.train_val_loader,
                optimizer=optimizer,
                likelihood_optimizer=None,
                loss=self.model.warmup_loss,
                epochs=self.train_cfg.warmup_epochs,
                eval_every=1, eval_train=True,
                callbacks=warmup_callbacks,
                metrics=metrics,
                gpu=self.run_cfg.gpu)

            self.engine.model.set_warming_up(False)

        # main training loop
        optimizer = self.model.get_optimizer(self.train_cfg.lr, self.train_cfg.weight_decay)
        likelihood_optimizer = None

        if isinstance(optimizer, (tuple, list)):
            likelihood_optimizer = optimizer[1]
            optimizer = optimizer[0]

        history = self.engine.train(
            train_data=self.dataset.train_loader,
            val_data=self.dataset.train_val_loader,
            optimizer=optimizer,
            likelihood_optimizer=likelihood_optimizer,
            loss=self.model.loss,
            epochs=self.train_cfg.epochs,
            eval_every=1,
            eval_train=True,
            callbacks=callbacks,
            metrics=metrics,
            gpu=self.run_cfg.gpu)

        self.dataset.train_dataset.to('cpu')
        self.dataset.train_val_dataset.to('cpu')
        self.dataset.warmup_dataset.to('cpu')

        return history

    def run(self) -> Dict[str, Any]:
        if self.run_cfg.job == 'train':
            self.train()

        results = self.evaluate()

        if self.run_cfg.save_model:
            self.model.save_to_storage()

        return results
