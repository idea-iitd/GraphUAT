import torch
import torch.nn.functional as F
import torch.distributions as D
import gpn.distributions as UD
from gpn.utils import to_one_hot


def loss_reduce(
        loss: torch.Tensor,
        reduction: str = 'sum') -> torch.Tensor:
    """utility function to reduce raw losses

    Args:
        loss (torch.Tensor): raw loss which should be reduced
        reduction (str, optional): reduction method ('sum' | 'mean' | 'none')

    Returns:
        torch.Tensor: reduced loss
    """

    if reduction == 'sum':
        return loss.sum()

    if reduction == 'mean':
        return loss.mean()

    if reduction == 'none':
        return loss

    raise ValueError(f'{reduction} is not a valid value for reduction')


def uce_loss(
        alpha: torch.Tensor,
        y: torch.Tensor,
        reduction: str = 'sum') -> torch.Tensor:
    """utility function computing uncertainty cross entropy /
    bayesian risk of cross entropy

    Args:
        alpha (torch.Tensor): parameters of Dirichlet distribution
        y (torch.Tensor): ground-truth class labels (not one-hot encoded)
        reduction (str, optional): reduction method ('sum' | 'mean' | 'none').
            Defaults to 'sum'.

    Returns:
        torch.Tensor: loss
    """

    if alpha.dim() == 1:
        alpha = alpha.view(1, -1)

    a_sum = alpha.sum(-1)
    a_true = alpha.gather(-1, y.view(-1, 1)).squeeze(-1)
    uce = a_sum.digamma() - a_true.digamma() 
    return loss_reduce(uce, reduction=reduction)


def uce_loss_soft(
        alpha: torch.Tensor,
        q: torch.Tensor,
        reduction: str = 'sum') -> torch.Tensor:
    """Expected UCE when the label is drawn from a categorical with probs ``q`` (per row).

    For each row i: ``sum_c q_ic * (digamma(S_i) - digamma(alpha_ic))`` with ``S_i = sum_j alpha_ij``.
    """
    if alpha.dim() == 1:
        alpha = alpha.view(1, -1)
    if q.dim() == 1:
        q = q.view(1, -1)
    if alpha.shape != q.shape:
        raise ValueError(f'alpha and q must match shape, got {alpha.shape} vs {q.shape}')
    q = q.clamp(min=1e-12)
    q = q / q.sum(dim=-1, keepdim=True)
    s = alpha.sum(dim=-1, keepdim=True)
    term = torch.digamma(s) - torch.digamma(alpha)
    uce = (q * term).sum(dim=-1)
    return loss_reduce(uce, reduction=reduction)


def entropy_reg(
        alpha: torch.Tensor,
        beta_reg: float,
        approximate: bool = False,
        reduction: str = 'sum') -> torch.Tensor:
    """calculates entopy regularizer

    Args:
        alpha (torch.Tensor): dirichlet-alpha scores
        beta_reg (float): regularization factor
        approximate (bool, optional): flag specifying if the entropy is approximated or not. Defaults to False.
        reduction (str, optional): loss reduction. Defaults to 'sum'.

    Returns:
        torch.Tensor: REG
    """

    if approximate:
        reg = UD.Dirichlet(alpha).entropy()
    else:
        reg = D.Dirichlet(alpha).entropy()

    reg = loss_reduce(reg, reduction=reduction)

    return -beta_reg * reg


def uce_loss_and_reg(
        alpha: torch.Tensor,
        y: torch.Tensor,
        beta_reg: float, 
        reduction: str = 'sum') -> torch.Tensor:
    """calculates uncertain cross-entropy and entropy regularization at the same time

    Args:
        alpha (torch.Tensor): dirichlet-alpha scores
        y (torch.Tensor): ground-truth labels
        beta_reg (float): regularization factor
        reduction (str, optional): loss reduction. Defaults to 'sum'.

    Returns:
        torch.Tensor: UCE + REG
    """

    uce = uce_loss(alpha, y, reduction='none')
    reg = entropy_reg(alpha, beta_reg, reduction='none')

    loss = uce + reg
    return loss_reduce(loss, reduction=reduction)


def cross_entropy(
        y_hat: torch.Tensor,
        y: torch.Tensor,
        reduction: str = 'mean') -> torch.Tensor:
    """``nll_loss`` on log-probabilities (``Prediction.log_soft`` in eval metrics).

    Args:
        y_hat (torch.Tensor): log-softmax ``[N, C]``
        y (torch.Tensor): class indices
        reduction (str, optional): loss reduction. Defaults to 'mean'.

    Returns:
        torch.Tensor: CE
    """

    y_idx = y.reshape(-1).long()
    return F.nll_loss(y_hat, y_idx, reduction=reduction).cpu().detach()


def soft_cross_entropy(
        log_p: torch.Tensor,
        q: torch.Tensor,
        reduction: str = 'mean') -> torch.Tensor:
    """cross-entropy ``-sum_c q_c log p_c`` against a target distribution ``q``, per row

    Args:
        log_p (torch.Tensor): log-probabilities ``[N, C]``
        q (torch.Tensor): target probabilities ``[N, C]``
        reduction (str, optional): loss reduction. Defaults to 'mean'.

    Returns:
        torch.Tensor: CE
    """

    return loss_reduce(-(q * log_p).sum(dim=-1), reduction=reduction)


def categorical_kl(
        p: torch.Tensor,
        q: torch.Tensor,
        reduction: str = 'sum',
        eps: float = 1e-12) -> torch.Tensor:
    """``KL(p || q)`` between categorical distributions, per row

    Args:
        p (torch.Tensor): probabilities ``[N, C]``, the first argument of the KL
        q (torch.Tensor): probabilities ``[N, C]``, the second argument of the KL
        reduction (str, optional): loss reduction. Defaults to 'sum'.
        eps (float, optional): probability floor before taking logs. Defaults to 1e-12.

    Returns:
        torch.Tensor: KL
    """

    p = p.clamp(min=eps)
    q = q.clamp(min=eps)
    p = p / p.sum(dim=-1, keepdim=True)
    q = q / q.sum(dim=-1, keepdim=True)
    return loss_reduce((p * (p.log() - q.log())).sum(dim=-1), reduction=reduction)


def bayesian_risk_sosq(
        alpha: torch.Tensor,
        y: torch.Tensor,
        reduction: str = 'sum') -> torch.Tensor:
    """bayesian-risk-loss of sum-of-squares

    Args:
        alpha (torch.Tensor): dirichlet-alpha scores
        y (torch.Tensor): ground-truth labels
        reduction (str, optional): loss reduction. Defaults to 'sum'.

    Returns:
        torch.Tensor: loss
    """

    alpha_0 = alpha.sum(dim=-1, keepdim=True)
    y_pred = alpha / alpha_0
    num_classes = alpha.size(-1)
    y_one_hot = to_one_hot(y, num_classes)
    loss_err = (y_one_hot - y_pred) ** 2
    loss_var = y_pred * (1 - y_pred) / (alpha_0 + 1.0)
    loss = (loss_err + loss_var).sum(-1)

    return loss_reduce(loss, reduction=reduction)
