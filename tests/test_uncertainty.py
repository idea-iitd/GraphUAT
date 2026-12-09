"""Eq. 1, 2 and 6 against their definitions, estimated by Monte Carlo."""
import torch
from torch.distributions import Dirichlet

from gpn.nn import dirichlet_uncertainty_terms, teacher_entropy


ALPHAS = torch.tensor([
    [1.0, 1.0, 1.0],
    [10.0, 1.0, 1.0],
    [5.0, 5.0, 5.0],
    [50.0, 40.0, 2.0],
    [1.0, 1.0, 200.0],
])


def categorical_entropy(p):
    return -(p * p.clamp(min=1e-30).log()).sum(dim=-1)


def test_decomposition_matches_monte_carlo():
    torch.manual_seed(0)
    p = Dirichlet(ALPHAS).sample((400_000,))

    total, aleatoric, epistemic = dirichlet_uncertainty_terms(ALPHAS)

    expected_total = categorical_entropy(p.mean(dim=0))
    expected_aleatoric = categorical_entropy(p).mean(dim=0)

    assert torch.allclose(total, expected_total, atol=3e-3)
    assert torch.allclose(aleatoric, expected_aleatoric, atol=3e-3)
    assert torch.allclose(epistemic, expected_total - expected_aleatoric, atol=5e-3)


def test_epistemic_is_nonnegative_and_shrinks_with_evidence():
    _, _, weak = dirichlet_uncertainty_terms(torch.tensor([[2.0, 2.0, 2.0]]))
    _, _, strong = dirichlet_uncertainty_terms(torch.tensor([[200.0, 200.0, 200.0]]))
    assert weak.item() > strong.item() > 0.0


def test_uniform_prior_values():
    total, aleatoric, epistemic = dirichlet_uncertainty_terms(torch.ones(1, 2))
    # for Dir(1, 1): H[mean] = log 2 and E[H[y|p]] = 1/2
    assert abs(total.item() - torch.log(torch.tensor(2.0)).item()) < 1e-6
    assert abs(aleatoric.item() - 0.5) < 1e-6
    assert abs(epistemic.item() - (torch.log(torch.tensor(2.0)).item() - 0.5)) < 1e-6


def test_teacher_entropy_is_in_nats():
    assert abs(teacher_entropy(torch.ones(1, 4) / 4).item() - torch.log(torch.tensor(4.0)).item()) < 1e-6
    assert abs(teacher_entropy(torch.tensor([[1.0, 0.0]])).item()) < 1e-6
