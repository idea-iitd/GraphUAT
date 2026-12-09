"""The Bayesian GCN teacher (§4.4): Depeweg decomposition, fixed weight samples, and the ELBO."""
import pytest
import torch

from gpn.layers.bayesian import gaussian_mixture_log_prob, gaussian_posterior_log_prob, get_sigma
from gpn.models import BayesianGCN
from gpn.nn import depeweg_uncertainty_terms, teacher_entropy
from gpn.utils.config import ModelConfiguration

from conftest import NUM_CLASSES, NUM_FEATURES, NUM_NODES


def bgcn_params(**overrides) -> ModelConfiguration:
    values = dict(model_name='BayesianGCN', seed=1, init_no=1, num_classes=NUM_CLASSES, dim_features=NUM_FEATURES,
                  dim_hidden=8, num_layers=2, bayesian_samples=4, pi=0.75, sigma_1=1.0, sigma_2=1e-6)
    values.update(overrides)
    return ModelConfiguration(**values)


def make_bgcn(**overrides) -> BayesianGCN:
    torch.manual_seed(0)
    model = BayesianGCN(bgcn_params(**overrides))
    # spread the posterior, so that weight samples differ visibly
    with torch.no_grad():
        for conv in (model.conv_1, model.conv_2):
            conv.w_rho.fill_(-1.0)
            conv.b_rho.fill_(-1.0)
    return model


# --------------------------------------------------------------------------------------------
# Depeweg


def test_depeweg_decomposition():
    generator = torch.Generator().manual_seed(0)
    softs = torch.softmax(torch.randn(5, 30, 4, generator=generator), dim=-1)

    total, aleatoric, epistemic = depeweg_uncertainty_terms(softs)

    assert torch.allclose(total, teacher_entropy(softs.mean(dim=1)))
    assert torch.allclose(aleatoric, torch.stack([teacher_entropy(softs[i]).mean() for i in range(5)]))
    assert torch.allclose(total, aleatoric + epistemic)
    # the mutual information is nonnegative (Jensen)
    assert (epistemic >= -1e-6).all()


def test_depeweg_epistemic_is_zero_when_samples_agree():
    softs = torch.softmax(torch.randn(3, 1, 4), dim=-1).expand(3, 10, 4)
    total, aleatoric, epistemic = depeweg_uncertainty_terms(softs)
    assert torch.allclose(epistemic, torch.zeros(3), atol=1e-6)
    assert torch.allclose(total, aleatoric)


# --------------------------------------------------------------------------------------------
# model


def test_num_layers_must_be_two():
    with pytest.raises(ValueError, match='2 layers'):
        BayesianGCN(bgcn_params(num_layers=3))
    assert make_bgcn().num_mp_layers == 2


def test_forward_without_sampling_uses_the_posterior_means(graph):
    model = make_bgcn().eval()
    prediction = model(graph, sample=False)
    assert prediction.softs.shape == (NUM_NODES, 1, NUM_CLASSES)
    assert torch.allclose(prediction.soft, model.forward_impl(graph, sample=False))
    assert torch.allclose(prediction.network_epistemic_uncertainty, torch.zeros(NUM_NODES), atol=1e-6)


def test_fixed_samples_are_repeatable_and_follow_the_seed(graph):
    model = make_bgcn().eval()
    model.fix_samples(7, seed=3)
    first, second = model(graph), model(graph)
    assert first.softs.shape == (NUM_NODES, 7, NUM_CLASSES)
    assert torch.equal(first.softs, second.softs)

    other = make_bgcn().eval()
    other.fix_samples(7, seed=4)
    assert not torch.allclose(first.softs, other(graph).softs)

    again = make_bgcn().eval()
    again.fix_samples(7, seed=3)
    assert torch.equal(first.softs, again(graph).softs)


def test_fixed_samples_equal_a_loop_over_single_samples(graph, monkeypatch):
    """The batched forward (one propagation for many samples) equals forward_impl with each sample's weights."""
    monkeypatch.setattr('gpn.models.bgcn.SAMPLE_CHUNK', 3)  # several chunks, the last one partial
    model = make_bgcn().eval()
    model.fix_samples(8, seed=1)
    batched = model(graph).softs

    for s in range(8):
        weights = {}
        for i, conv in ((1, model.conv_1), (2, model.conv_2)):
            weights[conv] = (conv.w_mu + getattr(model, f'eps_w{i}')[s] * get_sigma(conv.w_rho),
                             conv.b_mu + getattr(model, f'eps_b{i}')[s] * get_sigma(conv.b_rho))
        for conv, (w, b) in weights.items():
            monkeypatch.setattr(conv, 'forward_impl', lambda *_, w=w, b=b, **__: (w, b))
        single = model.forward_impl(graph, sample=True)
        assert torch.allclose(batched[:, s], single, atol=1e-6), s


def test_training_draws_fresh_weights_even_with_fixed_samples(graph):
    model = make_bgcn()
    model.fix_samples(5, seed=0)
    model.train()
    prediction = model(graph)
    assert prediction.softs.size(1) == 4  # bayesian_samples, not the fixed ones
    assert not torch.allclose(prediction.softs, model(graph).softs)


def test_fixed_samples_are_not_saved():
    model = make_bgcn()
    model.fix_samples(5, seed=0)
    assert not any(name.startswith('eps_') for name in model.state_dict())
    BayesianGCN(bgcn_params()).load_state_dict(model.state_dict())


def test_evaluation_settings_are_not_part_of_the_model_identity():
    base = bgcn_params()
    with_eval = bgcn_params(bayesian_eval_samples=100, bayesian_eval_seed=7)
    assert base.to_dict(ignore=base.default_ignore()) == with_eval.to_dict(ignore=with_eval.default_ignore())


# --------------------------------------------------------------------------------------------
# ELBO


def test_log_probabilities_are_averaged_over_weights():
    """The KL is averaged over the weights: standard BbB, summed over them, made the CoraML teacher underfit."""
    w = torch.randn(10, 4)
    mu, rho = torch.randn(10, 4), torch.full((10, 4), -2.0)
    prior = torch.stack([torch.log(0.75 * torch.distributions.Normal(0.0, 1.0).log_prob(v).exp()
                                   + 0.25 * torch.distributions.Normal(0.0, 1e-6).log_prob(v).exp() + 1e-10)
                         for v in w.flatten()]).mean()
    posterior = torch.distributions.Normal(mu, get_sigma(rho)).log_prob(w).mean()
    assert torch.allclose(gaussian_mixture_log_prob(w, 0.75, 1.0, 1e-6), prior, rtol=1e-4)
    assert torch.allclose(gaussian_posterior_log_prob(w, mu, rho), posterior, rtol=1e-4)


def test_elbo_terms(graph):
    model = make_bgcn().train()
    prediction = model(graph)
    loss = model.loss(prediction, graph)
    assert set(loss) == {'KL', 'NLL'}
    assert torch.allclose(loss['KL'], (prediction.log_q - prediction.log_prior).sum())
    assert loss['KL'].dim() == 0 and loss['NLL'].dim() == 0


# --------------------------------------------------------------------------------------------
# what the attribution tests measure on a Bayesian teacher (Tables 5-7)


def test_relative_improvement_by_hand():
    import numpy as np
    from graphuat.metrics import paired_improvement

    u = np.array([1.0, 0.5, 0.2, 0.0])
    u_top = np.array([0.5, 0.5, 0.1, 0.0])
    u_random = np.array([0.9, 0.25, 0.2, 0.0])
    stats = paired_improvement(u, u_top, u_random, relative=True)
    top, random = np.array([0.5, 0.0, 0.5, 0.0]), np.array([0.1, 0.5, 0.0, 0.0])
    assert stats['top'] == pytest.approx(top.mean())
    assert stats['random'] == pytest.approx(random.mean())
    assert stats['delta'] == pytest.approx((top - random).mean())
    assert paired_improvement(u, u_top, u_random)['top'] == pytest.approx(np.mean(u - u_top))


def test_teacher_measure_follows_the_target_type(graph):
    from conftest import TinyTeacher
    from graphuat.attribution.teacher import decomposition, improvement_statistics, teacher_uncertainty

    gcn = TinyTeacher()
    with torch.no_grad():
        p = gcn(graph)
    assert torch.equal(teacher_uncertainty(gcn, p, 'au'), teacher_entropy(p.soft))
    assert torch.equal(teacher_uncertainty(gcn, p, 'eu'), teacher_entropy(p.soft))
    assert decomposition(gcn, p, torch.arange(3)) == {}
    assert set(improvement_statistics(gcn, *[torch.rand(5).numpy() for _ in range(3)])) == {'stats'}

    bayesian = make_bgcn().eval()
    bayesian.fix_samples(6, seed=0)
    with torch.no_grad():
        p = bayesian(graph)
    total, aleatoric, epistemic = depeweg_uncertainty_terms(p.softs)
    assert torch.equal(teacher_uncertainty(bayesian, p, 'au'), aleatoric)
    assert torch.equal(teacher_uncertainty(bayesian, p, 'eu'), epistemic)
    with pytest.raises(ValueError):
        teacher_uncertainty(bayesian, p, 'tu')
    nodes = torch.tensor([4, 1])
    d = decomposition(bayesian, p, nodes)
    assert d['teacher_eu'] == epistemic[nodes].tolist() and d['teacher_tu'] == total[nodes].tolist()
    stats = improvement_statistics(bayesian, *[torch.rand(5).numpy() + 0.1 for _ in range(3)])
    assert stats['metric'] == 'relative' and set(stats) == {'metric', 'stats', 'stats_absolute'}


def test_interventions_measure_the_bayesian_teacher_on_the_same_draws(graph):
    """Both stages give each node the teacher's AU or EU after its own intervention, under the fixed draws."""
    from graphuat.attribution.feature import teacher_uncertainty_after
    from graphuat.attribution.network import teacher_uncertainty_after_removal

    teacher = make_bgcn().eval()
    teacher.fix_samples(6, seed=0)
    nodes = torch.tensor([3, 10])
    rows = torch.rand(2, NUM_FEATURES)
    for utype, index in (('au', 1), ('eu', 2)):
        after = teacher_uncertainty_after(teacher, graph, nodes, rows, utype)
        for i, node in enumerate(nodes.tolist()):
            modified = graph.clone()
            modified.x = graph.x.clone()
            modified.x[node] = rows[i]
            with torch.no_grad():
                expected = depeweg_uncertainty_terms(teacher(modified).softs)[index][node]
            assert after[i].item() == pytest.approx(expected.item(), abs=1e-6)

    # removing nothing gives the unperturbed EU, so u - u' carries no Monte Carlo noise
    removed = teacher_uncertainty_after_removal(teacher, graph, nodes, [torch.empty(0, dtype=torch.long)] * 2, 'eu')
    with torch.no_grad():
        assert torch.allclose(removed, teacher(graph).network_epistemic_uncertainty[nodes], atol=1e-6)
