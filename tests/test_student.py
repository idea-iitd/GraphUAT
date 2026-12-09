"""Stage 2 of the student, its safeguards, and config validation."""
import pytest
import torch

from gpn.models import GPN
from gpn.nn import dirichlet_uncertainty_terms
from gpn.utils.config import DataConfiguration, ModelConfiguration, RunConfiguration
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import to_dense_adj

from conftest import NUM_CLASSES, NUM_NODES, gpn_params, make_teacher_soft


def explicit_ppr(edge_index, K, teleport):
    """Pi = teleport * sum_{i<K} ((1-teleport) A)^i + ((1-teleport) A)^K, with A symmetric-normalized."""
    edge_index, weight = gcn_norm(edge_index, num_nodes=NUM_NODES, add_self_loops=True)
    A = to_dense_adj(edge_index, edge_attr=weight, max_num_nodes=NUM_NODES)[0]
    step = (1.0 - teleport) * A
    power, pi = torch.eye(NUM_NODES), torch.zeros(NUM_NODES, NUM_NODES)
    for _ in range(K):
        pi = pi + teleport * power
        power = power @ step
    return pi + power


@pytest.mark.parametrize('K', [1, 2, 3])
def test_propagation_equals_explicit_ppr(graph, teacher_cache, K):
    torch.save({'teacher_soft': make_teacher_soft(), 'num_mp_layers': K, 'meta': {}}, teacher_cache)
    model = GPN(gpn_params(teacher_cache, K=K))
    beta = torch.rand(NUM_NODES, NUM_CLASSES)

    propagated = model.propagation(beta, graph.edge_index)

    assert torch.allclose(propagated, explicit_ppr(graph.edge_index, K, 0.1) @ beta, atol=1e-5)


def test_K_must_equal_teacher_layers(teacher_cache):
    with pytest.raises(ValueError, match='num_mp_layers'):
        GPN(gpn_params(teacher_cache, K=3))


def test_teacher_is_required():
    with pytest.raises(ValueError, match='distill_teacher_path'):
        GPN(gpn_params('', distill_teacher_path=None))


def test_class_prior_comes_from_the_teacher(graph, teacher_cache):
    model = GPN(gpn_params(teacher_cache))
    model.prepare_for_training(graph)
    expected = make_teacher_soft()[graph.train_mask].mean(dim=0)
    assert torch.allclose(model.class_prior, expected)
    assert abs(model.class_prior.sum().item() - 1.0) < 1e-6


def test_forward_refuses_an_unset_prior(graph, teacher_cache):
    with pytest.raises(RuntimeError, match='class prior'):
        GPN(gpn_params(teacher_cache))(graph)


def test_checkpoint_carries_the_prior_and_output_ignores_masks_and_labels(graph, teacher_cache, tmp_path):
    torch.manual_seed(0)
    model = GPN(gpn_params(teacher_cache))
    model.prepare_for_training(graph)
    model.eval()
    expected = model(graph).alpha

    path = tmp_path / 'model.pt'
    model.save_to_file(path)
    loaded = GPN(gpn_params(teacher_cache))
    loaded.load_from_file(path)
    loaded.eval()

    other = graph.clone()
    other.train_mask = ~graph.train_mask
    other.y = (graph.y + 1) % NUM_CLASSES

    assert torch.equal(loaded(other).alpha, expected)


def test_prediction_uses_the_closed_forms(graph, teacher_cache):
    model = GPN(gpn_params(teacher_cache))
    model.prepare_for_training(graph)
    model.eval()
    prediction = model(graph)
    _, aleatoric, epistemic = dirichlet_uncertainty_terms(prediction.alpha)
    assert torch.equal(prediction.network_aleatoric_uncertainty, aleatoric)
    assert torch.equal(prediction.network_epistemic_uncertainty, epistemic)


@pytest.mark.parametrize('field, value', [
    ('train_mask', 'different masks'),
    ('dataset', 'another dataset'),
])
def test_mismatched_teacher_cache_is_rejected(graph, tmp_path, field, value):
    from gpn.utils import split_hash

    path = tmp_path / 'teacher_soft.pt'
    wrong_hash = 'x' if field == 'train_mask' else split_hash(graph)
    wrong_data = {'dataset': 'Other'} if field == 'dataset' else {'dataset': 'CoraML'}
    torch.save({'teacher_soft': make_teacher_soft(), 'num_mp_layers': 2,
                'meta': {'data': wrong_data, 'split_hash': wrong_hash}}, path)

    model = GPN(gpn_params(path))
    with pytest.raises(ValueError, match='does not match'):
        model.validate_data(graph, DataConfiguration(dataset='CoraML', split_no=1, split='random'))


@pytest.mark.parametrize('build', [
    lambda: ModelConfiguration(omega=1.5),
    lambda: ModelConfiguration(pre_train_mode='encodr'),
    lambda: ModelConfiguration(model_name='GAT'),
    lambda: DataConfiguration(split='randm'),
    lambda: RunConfiguration(job='trian'),
    lambda: RunConfiguration(gpu=-1),
])
def test_invalid_config_values_raise(build):
    with pytest.raises(ValueError):
        build()


def test_unknown_config_keys_raise():
    with pytest.raises(TypeError):
        ModelConfiguration(entropy_reg=1e-4)
    with pytest.raises(TypeError):
        ModelConfiguration(distill_omega=1.0)


def test_engine_copies_are_blocking():
    """A non-blocking GPU-to-CPU copy can be read before it finishes. Upstream's engine did this:
    labels arrived as garbage ("Target 4602056711411197382 is out of bounds") and metrics,
    including the early-stopping criterion, could read wrong values. On our L40S, 395 of 400
    immediately read copies were wrong, against 0 of 400 with blocking copies."""
    from pathlib import Path
    import gpn

    package = Path(gpn.__file__).parent
    offenders = [str(path) for path in package.rglob('*.py')
                 if 'non_blocking=True' in path.read_text(encoding='utf-8')]
    assert not offenders
