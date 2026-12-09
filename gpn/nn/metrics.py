import torch.distributions as D
import torch
from torch import Tensor
from gpn.utils import Prediction


def average_entropy(y_hat: Prediction, _) -> Tensor:
    """calculates the average entropy over all nodes in the prediction

    Args:
        y_hat (Prediction): models prediction
        _ (Any): placeholder for pipeline compatibility

    Returns:
        Tensor: average entropy
    """
    entropy = D.Categorical(y_hat.soft).entropy().mean()
    return entropy


def average_custom_uncertainty(y_hat: Prediction, _, key: str) -> Tensor:
    """Average a custom uncertainty tensor stored on Prediction by key."""
    value = getattr(y_hat, key, None)
    if value is None:
        return torch.as_tensor(float('nan'))
    if value.numel() == 0:
        return torch.as_tensor(float('nan'))
    return value.mean()
