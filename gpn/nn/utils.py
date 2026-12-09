from typing import Optional
from torch import Tensor
import pyblaze.nn.functional as X
from gpn.utils import Prediction
from .metrics import average_entropy, average_custom_uncertainty
from .loss import cross_entropy, soft_cross_entropy


def get_metrics(metrics):
    """get the functions implementing metrics from a list of strings naming those

    Args:
        metrics (list): list of metric names

    Returns:
        dict: functions implementing those metrics, by their logged name
    """

    if metrics is None:
        metrics = {}

    metrics_dict = {}

    for m in metrics:
        _m = get_metric(m)
        metrics_dict[_m[0]] = _m[1]

    return metrics_dict


def get_metric(metric: str):
    """return the function that implements the passed metric

    Args:
        metric (str): name of the metric

    Raises:
        NotImplementedError: raised if passed metric is not supported

    Returns:
        tuple: logged name and function implementing the desired metric
    """

    metric = metric.lower()

    if metric == 'accuracy':
        return metric, lambda y_hat, y: _metric_wrapper(
            X.metrics.accuracy, y_hat, y, key='hard')

    if metric == 'ce':
        # ``nll_loss`` expects log-probabilities (``log_softmax``), not ``log(softmax)`` of rounded probs.
        return 'CE', lambda y_hat, y: _metric_wrapper(
            cross_entropy, y_hat, y, key='log_soft')

    if metric == 'ce_teacher':
        # label-free: the student's early-stopping criterion
        return 'CE_teacher', lambda y_hat, y: soft_cross_entropy(
            y_hat.log_soft, y_hat.teacher_soft).cpu().detach()

    if metric == 'average_entropy':
        return 'average_entropy', lambda y_hat, y: _metric_wrapper(average_entropy, y_hat, y, key=None)

    if metric.startswith('avg_') and metric.endswith('_uncertainty'):
        return metric, lambda y_hat, y: average_custom_uncertainty(y_hat, y, key=metric[len('avg_'):])

    raise NotImplementedError(f'{metric} currently not implemented!')


def _metric_wrapper(metric: callable, y_hat: Prediction, y: Tensor, key: Optional[str] = None, **kwargs):
    """convenience function for easily computing metrics from model predictions"""

    if key is not None:
        y_hat = getattr(y_hat, key)
        return metric(y_hat, y, **kwargs)

    return metric(y_hat, y, **kwargs)
