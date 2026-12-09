"""Feature attribution (Sec. 3.3) and its evaluation (Sec. 4.3.1), on the synthetic graph."""
import numpy as np
import pytest
import torch
from scipy.stats import ttest_rel

from gpn.models import GPN, FeatureUncertainty
from gpn.nn import teacher_entropy
from graphuat.attribution.feature import (
    FeatureSettings, baseline_sets, choose_donors, deepshap_values, evaluate, explain, load_settings,
    most_similar, select_nodes, substitute, teacher_uncertainty_after)
from graphuat.metrics import paired_improvement

from conftest import NUM_CLASSES, NUM_FEATURES, NUM_NODES, TinyTeacher, gpn_params

SETTINGS = FeatureSettings(k=3, fraction=0.25, max_uncertain=1000, max_baselines=1000, seed=7)


@pytest.fixture
def student(teacher_cache):
    torch.manual_seed(0)
    model = GPN(gpn_params(teacher_cache))
    model.set_class_prior(torch.tensor([0.5, 0.3, 0.2]))
    return model.eval()


def test_wrapper_reproduces_feature_uncertainty(student, graph):
    prediction = student(graph)
    with torch.no_grad():
        au = FeatureUncertainty(student, 'au')(graph.x).squeeze(-1)
        eu = FeatureUncertainty(student, 'eu')(graph.x).squeeze(-1)
    assert torch.equal(au, prediction.feature_aleatoric_uncertainty)
    assert torch.equal(eu, prediction.feature_epistemic_uncertainty)


def test_wrapper_rejects_unknown_type(student):
    with pytest.raises(ValueError):
        FeatureUncertainty(student, 'tu')


def test_select_nodes_takes_test_nodes_and_caps(graph):
    u = torch.rand(NUM_NODES, generator=torch.Generator().manual_seed(0))
    test = graph.test_mask.nonzero(as_tuple=True)[0]
    uncertain = select_nodes(u, graph.test_mask, 0.25, cap=1000)

    size = int(0.25 * test.numel())
    assert uncertain.numel() == size
    assert graph.test_mask[uncertain].all()
    assert torch.equal(u[uncertain], u[test].sort(descending=True).values[:size])

    capped = select_nodes(u, graph.test_mask, 0.25, cap=2)
    assert torch.equal(capped, uncertain[:2])


def test_baselines_are_the_lowest_uncertainty_nodes_of_the_predicted_class():
    u = torch.tensor([0.9, 0.1, 0.5, 0.3, 0.2, 0.8, 0.4, 0.7])
    predicted = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    baselines = baseline_sets(u, predicted, torch.tensor([0, 1]), fraction=0.5, max_size=1000)
    assert baselines[0].tolist() == [1, 3]
    assert baselines[1].tolist() == [4, 6]
    assert baseline_sets(u, predicted, torch.tensor([0]), fraction=0.5, max_size=1)[0].tolist() == [1]


def test_dot_and_cosine_pick_different_donors():
    z = torch.tensor([[1.0, 0.0], [10.0, 10.0], [0.9, 0.1]])
    nodes, candidates = torch.tensor([0]), torch.tensor([1, 2])
    assert most_similar(z, nodes, candidates, 'dot').tolist() == [1]
    assert most_similar(z, nodes, candidates, 'cosine').tolist() == [2]


def test_donors_come_from_the_certain_nodes_of_the_same_class():
    # nodes 0 and 1 are uncertain; node 3 (class 1) is most similar to node 0 but of another class
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.0], [5.0, 0.0], [0.0, 2.0], [0.0, 9.0]])
    predicted = torch.tensor([0, 1, 0, 1, 1, 1])
    certain = {0: torch.tensor([2]), 1: torch.tensor([3, 4])}
    donors, kept = choose_donors(z, torch.tensor([0, 1]), predicted, certain, 'dot')
    assert kept.tolist() == [True, True]
    assert donors.tolist() == [2, 4]  # node 5 is more similar to node 1, but not certain


def test_donors_exclude_the_uncertain_nodes_and_drop_nodes_without_one():
    z = torch.eye(4)
    predicted = torch.tensor([0, 0, 1, 1])
    # class 0's certain set holds an uncertain node; class 1's holds nothing else
    certain = {0: torch.tensor([1, 0]), 1: torch.tensor([2])}
    donors, kept = choose_donors(z, torch.tensor([0, 2]), predicted, certain, 'dot')
    assert kept.tolist() == [True, False]
    assert donors.tolist() == [1]

def test_substitute_copies_only_the_chosen_features_from_the_donor():
    x = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    shap = torch.tensor([[0.0, 5.0, -1.0, 3.0, 1.0]])
    rows = substitute(x, torch.tensor([0]), shap, torch.tensor([3]), 2, torch.Generator().manual_seed(1))

    assert sorted(rows['top_index'][0].tolist()) == [1, 3]
    assert rows['top'][0].tolist() == [0.0, 16.0, 2.0, 18.0, 4.0]
    random_index = rows['random_index'][0]
    assert random_index.unique().numel() == 2
    expected = x[0].clone()
    expected[random_index] = x[3, random_index]
    assert torch.equal(rows['random'][0], expected)

    again = substitute(x, torch.tensor([0]), shap, torch.tensor([3]), 2, torch.Generator().manual_seed(1))
    assert torch.equal(again['random_index'], rows['random_index'])


def test_teacher_uncertainty_after_isolates_each_node(graph):
    teacher = TinyTeacher().eval()
    nodes = torch.tensor([3, 7, 11])
    rows = torch.rand(3, NUM_FEATURES, generator=torch.Generator().manual_seed(2))
    x_before = graph.x.clone()

    entropy = teacher_uncertainty_after(teacher, graph, nodes, rows, 'au')

    for i, node in enumerate(nodes.tolist()):
        modified = graph.clone()
        modified.x[node] = rows[i]
        with torch.no_grad():
            expected = teacher_entropy(teacher(modified).soft[node])
        assert torch.isclose(entropy[i], expected, atol=1e-6)
    assert torch.equal(graph.x, x_before)


def test_paired_improvement_matches_scipy():
    rng = np.random.default_rng(0)
    u = rng.random(50) + 1.0
    u_top, u_random = u - rng.random(50), u - 0.1 * rng.random(50)
    stats = paired_improvement(u, u_top, u_random)

    top, random = u - u_top, u - u_random
    delta = top - random
    assert stats['top'] == pytest.approx(top.mean())
    assert stats['top_se'] == pytest.approx(top.std(ddof=1) / np.sqrt(50))
    assert stats['delta'] == pytest.approx(delta.mean())
    assert stats['cohens_dz'] == pytest.approx(delta.mean() / delta.std(ddof=1))
    result = ttest_rel(top, random, alternative='greater')
    assert stats['t_stat'] == pytest.approx(result.statistic)
    assert stats['p_value'] == pytest.approx(result.pvalue)


def test_deepshap_values_are_finite(student, graph):
    wrapper = FeatureUncertainty(student, 'eu').eval()
    predicted = student.feature_alpha(graph.x)[0].argmax(dim=-1)
    nodes = torch.tensor([0, 1, 2, 3])
    baselines = {c: torch.arange(NUM_NODES)[:10] for c in range(NUM_CLASSES)}
    result = deepshap_values(wrapper, graph.x, nodes, predicted, baselines)
    assert result['shap'].shape == (4, NUM_FEATURES)
    assert torch.isfinite(result['shap']).all() and torch.isfinite(result['residual']).all()


def test_evaluate_end_to_end(student, graph):
    explanation = explain(student, graph.x, graph.test_mask, SETTINGS)
    results = evaluate(TinyTeacher().eval(), graph, explanation, SETTINGS, 'dot')
    predicted = explanation['predicted']
    for utype in ('au', 'eu'):
        r = results[utype]
        stats, diagnostics = r['stats'], r['diagnostics']
        assert stats['n_nodes'] + diagnostics['n_without_donor'] == int(0.25 * graph.test_mask.sum())
        assert np.isfinite([stats['top'], stats['random'], stats['delta']]).all()
        nodes, donors = torch.tensor(r['nodes']), torch.tensor(r['donors'])
        assert torch.equal(predicted[donors], predicted[nodes])
        assert not set(r['donors']) & set(explanation[utype]['uncertain'].tolist())
        for node, donor in zip(r['nodes'], r['donors']):
            assert donor in explanation[utype]['baselines'][int(predicted[node])].tolist()


def test_ogbn_arxiv_uses_k10():
    assert load_settings('ogbn-arxiv').k == 10
    assert load_settings('CoraML').k == 100
    assert load_settings('CoraML', k=5).k == 5
