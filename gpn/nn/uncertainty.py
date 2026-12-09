"""Uncertainty formulas of the paper. This is the only place they are defined."""
from typing import Tuple
import torch
from torch import Tensor

EPS = 1e-12


def dirichlet_uncertainty_terms(alpha: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Closed-form uncertainty decomposition of ``Dir(alpha)``, per row.

    Args:
        alpha (Tensor): concentration parameters ``[..., C]``

    Returns:
        Tuple[Tensor, Tensor, Tensor]: total, aleatoric (Eq. 1) and epistemic (Eq. 2)
            uncertainty, each ``[...]``, in nats. Epistemic is total minus aleatoric.
    """

    alpha_0 = alpha.sum(dim=-1, keepdim=True)
    probs = (alpha / alpha_0.clamp(min=EPS)).clamp(min=EPS)

    total = -(probs * probs.log()).sum(dim=-1)
    aleatoric = -(probs * (torch.digamma(alpha + 1.0) - torch.digamma(alpha_0 + 1.0))).sum(dim=-1)

    return total, aleatoric, total - aleatoric


def teacher_entropy(probs: Tensor) -> Tensor:
    """Teacher uncertainty (Eq. 6): Shannon entropy of its predictive distribution, in nats."""

    probs = probs.clamp(min=EPS)
    return -(probs * probs.log()).sum(dim=-1)


def depeweg_uncertainty_terms(softs: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Depeweg et al.'s decomposition of a Bayesian model's uncertainty, from sampled predictions (§4.4).

    Args:
        softs (Tensor): class probabilities of S weight samples ``[..., S, C]``

    Returns:
        Tuple[Tensor, Tensor, Tensor]: total (entropy of the mean prediction), aleatoric (mean entropy of
            the samples) and epistemic (their difference, the mutual information) uncertainty, each
            ``[...]``, in nats.
    """

    total = teacher_entropy(softs.mean(dim=-2))
    aleatoric = teacher_entropy(softs).mean(dim=-1)
    return total, aleatoric, total - aleatoric
