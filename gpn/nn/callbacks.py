import pyblaze.nn as xnn
from gpn.utils import TrainingConfiguration


def get_callbacks_from_config(train_cfg: TrainingConfiguration) -> list:
    """returns the early-stopping callback specified in the training configuration"""

    if train_cfg.stopping_mode is None or train_cfg.stopping_patience <= 0:
        return []

    return [xnn.callbacks.EarlyStopping(
        patience=train_cfg.stopping_patience,
        restore_best=train_cfg.stopping_restore_best,
        metric=train_cfg.stopping_metric,
        minimize=train_cfg.stopping_minimize)]
