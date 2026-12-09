"""The student must not depend on gold labels (Sec. 3.2). Gold labels are only for teacher training, splits and reported accuracy."""
import copy

import pytest
import torch

import gpn.experiments.dataset as dataset_module
from gpn.data.dataset_provider import InMemoryDatasetProvider
from gpn.experiments import TransductiveExperiment
from gpn.utils.config import configs_from_dict

from conftest import NUM_CLASSES, NUM_FEATURES, make_graph, make_teacher_soft


class SyntheticDataset(list):
    num_classes = NUM_CLASSES
    num_features = NUM_FEATURES


def config(tmp_path, cache, pre_train_mode):
    return {
        'run': dict(job='train', experiment_name='models', experiment_directory=str(tmp_path),
                    save_model=False, gpu=False, log=False),
        'data': dict(dataset='synthetic', split='random', split_no=1, root='.',
                     train_samples_per_class=0.5, val_samples_per_class=0.25, test_samples_per_class=0.25),
        'model': dict(model_name='GPN', seed=1, init_no=1, dim_hidden=8, dropout_prob=0.5, num_layers=2, K=2,
                      alpha_teleport=0.1, add_self_loops=True, radial_layers=2, maf_layers=0, gaussian_layers=0,
                      dim_latent=4, alpha_evidence_scale='latent-new', flow_weight_decay=0.0,
                      use_batched_flow=True, pre_train_mode=pre_train_mode, loss_reduction='sum',
                      distill_teacher_path=str(cache)),
        'training': dict(epochs=25, stopping_mode='default', stopping_patience=5, stopping_restore_best=True,
                         stopping_metric='val_CE_teacher', stopping_minimize=True, warmup_epochs=5,
                         lr=0.01, weight_decay=0.001),
    }


def train(monkeypatch, tmp_path, cache, pre_train_mode, y):
    graph = make_graph()
    graph.y = y

    def fake_manager(**_):
        return SyntheticDataset([graph])

    monkeypatch.setattr(dataset_module, 'DatasetManager', fake_manager)
    experiment = TransductiveExperiment(*configs_from_dict(config(tmp_path, cache, pre_train_mode)))
    history = experiment.train()
    results = experiment.evaluate()
    return copy.deepcopy(experiment.model.state_dict()), history, results


@pytest.mark.parametrize('pre_train_mode', ['flow', 'encoder'])
def test_permuting_gold_labels_leaves_training_unchanged(monkeypatch, tmp_path, teacher_cache, pre_train_mode):
    y = make_graph().y
    permuted = y[torch.randperm(y.size(0), generator=torch.Generator().manual_seed(7))]
    assert not torch.equal(y, permuted)

    state, _, results = train(monkeypatch, tmp_path / 'a', teacher_cache, pre_train_mode, y)
    other_state, _, other_results = train(monkeypatch, tmp_path / 'b', teacher_cache, pre_train_mode, permuted)

    assert state.keys() == other_state.keys()
    for key, value in state.items():
        assert torch.equal(value, other_state[key]), key
    assert results['val_CE_teacher'] == other_results['val_CE_teacher']

    # guards against the test passing vacuously: gold labels did reach the reported metrics
    assert results['test_accuracy'] != other_results['test_accuracy'] or results['val_CE'] != other_results['val_CE']


def test_early_stopping_criterion_is_the_teacher_cross_entropy(monkeypatch, tmp_path, teacher_cache):
    state, _, results = train(monkeypatch, tmp_path, teacher_cache, 'flow', make_graph().y)
    assert 'val_CE_teacher' in results

    graph = make_graph()
    from gpn.models import GPN
    from conftest import gpn_params
    model = GPN(gpn_params(teacher_cache, dropout_prob=0.5))
    model.load_state_dict(state)
    model.eval()
    prediction = model(graph)
    expected = -(make_teacher_soft()[graph.val_mask] * prediction.log_soft[graph.val_mask]).sum(dim=-1).mean()
    assert abs(results['val_CE_teacher'] - expected.item()) < 1e-5


def test_permuting_gold_labels_leaves_feature_attribution_unchanged(teacher_cache):
    from gpn.models import GPN
    from graphuat.attribution.feature import FeatureSettings, evaluate, explain
    from conftest import TinyTeacher, gpn_params

    torch.manual_seed(0)
    student = GPN(gpn_params(teacher_cache)).eval()
    student.set_class_prior(torch.tensor([0.5, 0.3, 0.2]))
    teacher = TinyTeacher().eval()
    settings = FeatureSettings(k=3)

    outputs = []
    for seed in (None, 7):
        graph = make_graph()
        if seed is not None:
            graph.y = graph.y[torch.randperm(graph.y.size(0), generator=torch.Generator().manual_seed(seed))]
        explanation = explain(student, graph.x, graph.test_mask, settings)
        outputs.append((explanation, evaluate(teacher, graph, explanation, settings, 'dot')))

    (explanation, results), (other_explanation, other_results) = outputs
    for utype in ('au', 'eu'):
        for key in ('uncertain', 'shap'):
            assert torch.equal(explanation[utype][key], other_explanation[utype][key]), key
        assert results[utype] == other_results[utype]


def test_permuting_gold_labels_leaves_network_attribution_unchanged(teacher_cache):
    from gpn.models import GPN
    from graphuat.attribution.network import NetworkSettings, evaluate, explain
    from conftest import TinyTeacher, gpn_params

    torch.manual_seed(0)
    student = GPN(gpn_params(teacher_cache)).eval()
    student.set_class_prior(torch.tensor([0.5, 0.3, 0.2]))
    teacher = TinyTeacher().eval()
    settings = NetworkSettings(k=3, fraction=0.5)

    outputs = []
    for seed in (None, 7):
        graph = make_graph()
        if seed is not None:
            graph.y = graph.y[torch.randperm(graph.y.size(0), generator=torch.Generator().manual_seed(seed))]
        explanation = explain(student, graph, settings)
        outputs.append((explanation, evaluate(teacher, graph, explanation, settings)))

    (explanation, results), (other_explanation, other_results) = outputs
    for utype in ('au', 'eu'):
        assert torch.equal(explanation[utype]['uncertain'], other_explanation[utype]['uncertain'])
        for a, b in zip(explanation[utype]['scores'], other_explanation[utype]['scores']):
            assert torch.equal(a, b)
    assert results == other_results
