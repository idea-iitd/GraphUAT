"""The terms of the distillation objective, and its relation to the unweighted objective UCE - 1e-4 H + KL."""
import torch
from torch.distributions import Categorical, Dirichlet, kl_divergence

from gpn.distributions import Dirichlet as ApproximateDirichlet
from gpn.models import GPN
from gpn.nn import categorical_kl, entropy_reg, uce_loss_soft

from conftest import gpn_params, make_teacher_soft


def test_soft_uce_is_expected_negative_log_likelihood():
    torch.manual_seed(0)
    alpha = torch.tensor([[3.0, 2.0, 7.0], [1.5, 20.0, 1.0]])
    q = torch.tensor([[0.2, 0.3, 0.5], [0.7, 0.1, 0.2]])

    p = Dirichlet(alpha).sample((600_000,))
    monte_carlo = -(q * p.clamp(min=1e-30).log()).sum(dim=-1).mean(dim=0)

    assert torch.allclose(uce_loss_soft(alpha, q, reduction='none'), monte_carlo, atol=3e-3)


def test_kl_direction_is_student_to_teacher():
    student = torch.tensor([[0.7, 0.2, 0.1]])
    teacher = torch.tensor([[0.2, 0.5, 0.3]])

    forward = kl_divergence(Categorical(probs=student), Categorical(probs=teacher))
    reverse = kl_divergence(Categorical(probs=teacher), Categorical(probs=student))

    assert torch.allclose(categorical_kl(student, teacher, reduction='none'), forward)
    assert not torch.allclose(categorical_kl(student, teacher, reduction='none'), reverse)


def test_regularizer_is_negative_dirichlet_entropy():
    alpha = torch.tensor([[3.0, 2.0, 7.0], [1.5, 20.0, 1.0], [400.0, 300.0, 500.0]])
    expected = -0.5 * Dirichlet(alpha).entropy().sum()
    assert torch.allclose(entropy_reg(alpha, 0.5, approximate=True, reduction='sum'), expected, atol=1e-3)
    # the large-a0 branch of the approximation must stay close to the exact value
    large = torch.tensor([[5000.0, 4000.0, 3000.0]])
    assert abs(ApproximateDirichlet(large).entropy().item() - Dirichlet(large).entropy().item()) < 0.05


def _gradients(model, loss):
    model.zero_grad()
    loss.backward()
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


def test_unweighted_objective_is_omega_half_lambda_5e5(graph, teacher_cache):
    """Unweighted objective: UCE - 1e-4 H + 1.0 KL. omega=0.5, lambda_reg=5e-5 is exactly half, values and gradients."""
    torch.manual_seed(0)
    model = GPN(gpn_params(teacher_cache, omega=0.5, lambda_reg=5e-5))
    model.prepare_for_training(graph)
    teacher = make_teacher_soft()
    mask = graph.train_mask

    prediction = model(graph)
    new_terms = model.loss(prediction, graph)
    new_loss = sum(new_terms.values())
    new_gradients = _gradients(model, new_loss)

    prediction = model(graph)
    alpha = prediction.alpha[mask]
    source_loss = (uce_loss_soft(alpha, teacher[mask], reduction='sum')
                   + entropy_reg(alpha, 1e-4, approximate=True, reduction='sum')
                   + 1.0 * categorical_kl(prediction.soft[mask], teacher[mask], reduction='sum'))
    source_gradients = _gradients(model, source_loss)

    assert torch.allclose(new_loss, 0.5 * source_loss, rtol=1e-5)
    for new, source in zip(new_gradients, source_gradients):
        assert torch.allclose(new, 0.5 * source, rtol=1e-3, atol=1e-6)


def test_omega_and_lambda_are_arguments(graph, teacher_cache):
    torch.manual_seed(0)
    model = GPN(gpn_params(teacher_cache, omega=0.25, lambda_reg=1e-3))
    model.prepare_for_training(graph)
    teacher = make_teacher_soft()
    mask = graph.train_mask

    prediction = model(graph)
    terms = model.loss(prediction, graph)
    alpha = prediction.alpha[mask]

    assert torch.allclose(terms['UCE'], 0.75 * uce_loss_soft(alpha, teacher[mask], reduction='sum'))
    assert torch.allclose(terms['KL'], 0.25 * categorical_kl(prediction.soft[mask], teacher[mask], reduction='sum'))
    assert torch.allclose(terms['REG'], entropy_reg(alpha, 1e-3, approximate=True, reduction='sum'))


def test_defaults_are_the_papers(graph, teacher_cache):
    """omega=0.5 and App. G.2's lambda=1e-4."""
    params = gpn_params(teacher_cache)
    assert params.omega == 0.5 and params.lambda_reg == 1e-4
