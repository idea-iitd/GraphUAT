"""Alignment metrics on cases with known answers."""
import pytest
import torch
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from graphuat.metrics import alignment_metrics


def test_identical_distributions():
    p = torch.softmax(torch.randn(50, 4, generator=torch.Generator().manual_seed(0)), dim=-1)
    m = alignment_metrics(p, p)
    assert m['n_nodes'] == 50
    assert m['fidelity'] == 1.0 and m['fidelity_std'] == 0.0
    assert m['kappa'] == 1.0
    assert abs(m['kl_student_teacher']) < 1e-6
    assert m['spearman_rho'] == pytest.approx(1.0)


def test_known_values():
    teacher = torch.tensor([[.9, .1], [.8, .2], [.3, .7], [.4, .6]])
    student = torch.tensor([[.6, .4], [.2, .8], [.1, .9], [.45, .55]])
    m = alignment_metrics(teacher, student)

    assert m['fidelity'] == 0.75
    assert m['fidelity_std'] == pytest.approx((0.75 * 0.25) ** 0.5)
    assert m['kappa'] == pytest.approx(cohen_kappa_score([0, 0, 1, 1], [0, 1, 1, 1]))
    expected_kl = (student * (student.log() - teacher.log())).sum(dim=-1).mean().item()
    assert m['kl_student_teacher'] == pytest.approx(expected_kl, abs=1e-6)


def test_mask_restricts_nodes():
    p = torch.tensor([[.9, .1], [.8, .2], [.3, .7]])
    q = torch.tensor([[.9, .1], [.2, .8], [.3, .7]])
    assert alignment_metrics(p, q, torch.tensor([True, False, True]))['fidelity'] == 1.0
    assert alignment_metrics(p, q)['fidelity'] == pytest.approx(2 / 3)


def test_spearman_uses_entropy():
    p = torch.softmax(torch.randn(40, 3, generator=torch.Generator().manual_seed(0)), dim=-1)
    q = torch.softmax(torch.randn(40, 3, generator=torch.Generator().manual_seed(1)), dim=-1)
    entropy = lambda x: -(x * x.log()).sum(dim=-1).numpy()
    rho, p_value = spearmanr(entropy(p), entropy(q))
    m = alignment_metrics(p, q)
    assert m['spearman_rho'] == pytest.approx(rho, abs=1e-6)
    assert m['spearman_p'] == pytest.approx(p_value, rel=1e-3)
