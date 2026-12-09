"""Network attribution (Sec. 3.4) and its evaluation (Sec. 4.3.2), on the synthetic graph."""
import numpy as np
import pytest
import torch
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph, subgraph

from gpn.models import GPN
from gpn.nn import teacher_entropy
from graphuat.attribution.network import (
    NetworkSettings, evaluate, explain, load_settings, neighbourhoods, removal_scores, removal_sets,
    student_evidence, teacher_uncertainty_after_removal, uncertainty)

from conftest import NUM_NODES, TinyTeacher, gpn_params

SETTINGS = NetworkSettings(k=3, fraction=0.5, max_uncertain=1000, seed=7)


@pytest.fixture
def student(teacher_cache):
    torch.manual_seed(0)
    model = GPN(gpn_params(teacher_cache))
    model.set_class_prior(torch.tensor([0.5, 0.3, 0.2]))
    return model.eval()


def without(graph, u):
    """The graph with every edge incident to u dropped."""
    masked = graph.clone()
    keep = (graph.edge_index[0] != u) & (graph.edge_index[1] != u)
    masked.edge_index = graph.edge_index[:, keep]
    return masked


def test_student_evidence_matches_the_forward(student, graph):
    beta_ft, alpha = student_evidence(student, graph)
    assert beta_ft.dtype == alpha.dtype == torch.float64
    prediction = student(graph)
    assert torch.allclose(alpha.float(), prediction.alpha, rtol=1e-5)
    assert torch.allclose(uncertainty(alpha, 'au').float(), prediction.network_aleatoric_uncertainty, atol=1e-5)
    assert torch.allclose(uncertainty(alpha, 'eu').float(), prediction.network_epistemic_uncertainty, atol=1e-6)


def test_neighbourhoods_are_the_two_hop_neighbourhood_without_the_node(graph):
    nodes = torch.arange(NUM_NODES)
    for v, hood in zip(nodes.tolist(), neighbourhoods(graph.edge_index, nodes, NUM_NODES, 2)):
        expected = set(k_hop_subgraph(v, 2, graph.edge_index, num_nodes=NUM_NODES)[0].tolist()) - {v}
        assert set(hood.tolist()) == expected


def test_score_is_the_student_on_the_graph_without_the_neighbour(student, graph):
    beta_ft, alpha = student_evidence(student, graph)
    v = torch.tensor([5])
    cand = neighbourhoods(graph.edge_index, v, NUM_NODES, 2)
    scores = removal_scores(student.propagation, beta_ft, graph.edge_index, {'au': v, 'eu': v},
                            {'au': cand, 'eu': cand})
    for utype in ('au', 'eu'):
        for j, u in enumerate(cand[0].tolist()):
            after = student(without(graph, u))
            field = 'network_aleatoric_uncertainty' if utype == 'au' else 'network_epistemic_uncertainty'
            expected = uncertainty(alpha[5:6], utype).float() - getattr(after, field)[5]
            assert torch.allclose(scores[utype][0][j].float(), expected[0], atol=1e-5)


def test_removal_renormalises_unlike_the_subtraction(student, graph):
    """A neighbour without evidence contributes nothing to α_v, so the paper's subtraction scores it 0;
    removing it still changes the weights of everyone else."""
    beta_ft, _ = student_evidence(student, graph)
    v = torch.tensor([5])
    u = graph.edge_index[1][graph.edge_index[0] == 5][0].item()
    beta_ft[u] = 0.0
    cand = [torch.tensor([u])]
    score = removal_scores(student.propagation, beta_ft, graph.edge_index, {'eu': v}, {'eu': cand})['eu'][0]
    assert score.abs().item() > 1e-8


def test_candidates_exclude_the_target(student, graph):
    explanation = explain(student, graph, SETTINGS)
    for utype in ('au', 'eu'):
        e = explanation[utype]
        for v, cand, score in zip(e['uncertain'].tolist(), e['candidates'], e['scores']):
            hood = k_hop_subgraph(v, 2, graph.edge_index, num_nodes=NUM_NODES)[0]
            assert v not in cand.tolist()
            assert set(cand.tolist()) == set(hood.tolist()) - {v}
            assert score.shape == cand.shape and score.dtype == torch.float64


def test_uncertain_nodes_are_the_most_uncertain_test_nodes(student, graph):
    explanation = explain(student, graph, SETTINGS)
    test = graph.test_mask.nonzero(as_tuple=True)[0]
    for utype in ('au', 'eu'):
        e = explanation[utype]
        assert graph.test_mask[e['uncertain']].all()
        assert e['uncertain'].numel() == int(SETTINGS.fraction * test.numel())
        rest = test[~torch.isin(test, e['uncertain'])]
        assert e['u'][e['uncertain']].min() >= e['u'][rest].max()


def test_removal_sets():
    candidates = [torch.tensor([3, 4, 5, 6, 7]), torch.tensor([1, 2]), torch.tensor([8, 9, 10, 11])]
    scores = [torch.tensor([0.1, 0.5, -0.2, 0.3, 0.0]), torch.tensor([1.0, 2.0]), torch.tensor([-1.0, -2.0, 0.0, -0.1])]
    top, random = removal_sets(candidates, scores, 2, torch.Generator().manual_seed(1))
    # only neighbours whose removal lowers u, largest first, at most k
    assert top[0].tolist() == [4, 6]
    assert top[1].tolist() == [2, 1]
    assert top[2].numel() == 0
    # random: k from all candidates, regardless of score
    assert set(random[0].tolist()) <= {3, 4, 5, 6, 7} and random[0].numel() == 2
    assert random[2].numel() == 2
    top, _ = removal_sets(candidates, scores, 10, torch.Generator().manual_seed(1))
    assert top[0].tolist() == [4, 6, 3]
    again = removal_sets(candidates, scores, 2, torch.Generator().manual_seed(1))[1]
    assert all(torch.equal(a, b) for a, b in zip(random, again))


def test_masking_edges_equals_deleting_nodes(graph):
    teacher = TinyTeacher().eval()
    v, drop = 0, torch.tensor([3, 11, 17])
    masked = teacher_uncertainty_after_removal(teacher, graph, torch.tensor([v]), [drop], 'au')[0]

    keep = torch.ones(NUM_NODES, dtype=torch.bool)
    keep[drop] = False
    edge_index, _ = subgraph(keep, graph.edge_index, relabel_nodes=True, num_nodes=NUM_NODES)
    reduced = Data(x=graph.x[keep], edge_index=edge_index)
    position = int(keep[:v].sum())
    with torch.no_grad():
        deleted = teacher_entropy(teacher(reduced).soft[position])
    assert torch.allclose(masked, deleted, atol=1e-6)


def test_teacher_uncertainty_after_removal_restores_the_graph(graph):
    teacher = TinyTeacher().eval()
    with torch.no_grad():
        before = teacher_entropy(teacher(graph).soft)
    nodes = torch.tensor([0, 1])
    after = teacher_uncertainty_after_removal(teacher, graph, nodes, [torch.empty(0, dtype=torch.long)] * 2, 'eu')
    assert torch.allclose(after, before[nodes], atol=1e-6)


def test_evaluate_end_to_end(student, graph):
    explanation = explain(student, graph, SETTINGS)
    results = evaluate(TinyTeacher().eval(), graph, explanation, SETTINGS)
    k = SETTINGS.k
    for utype in ('au', 'eu'):
        e = explanation[utype]
        position = {v: i for i, v in enumerate(e['uncertain'].tolist())}
        everything, table = results['all'][utype], results['more_than_k'][utype]
        assert all(n > k for n in table['n_candidates'])
        d = table['diagnostics']
        assert d['n_uncertain'] - d['n_at_most_k'] == d['n_no_positive'] + d['n_evaluated'] == \
            d['n_no_positive'] + len(table['nodes'])
        assert everything['diagnostics']['n_no_positive'] + len(everything['nodes']) == d['n_uncertain']
        for r in (everything, table):
            assert np.isfinite([r['stats']['top'], r['stats']['random'], r['stats']['delta']]).all()
            for v, n, top, random in zip(r['nodes'], r['n_candidates'], r['top'], r['random']):
                i = position[v]
                score = dict(zip(e['candidates'][i].tolist(), e['scores'][i].tolist()))
                assert v not in top and v not in random
                assert 1 <= len(top) <= k and all(score[u] > 0 for u in top)
                assert len(random) == min(k, n)
                assert sum(s > 0 for s in score.values()) >= len(top)


def test_network_settings():
    assert load_settings('CoraML').k == 10
    assert load_settings('ogbn-arxiv').k == 10
    assert load_settings('CoraML', k=50).k == 50


def test_too_few_nodes_gives_no_statistics(student, graph):
    explanation = explain(student, graph, SETTINGS)
    results = evaluate(TinyTeacher().eval(), graph, explanation, NetworkSettings(k=NUM_NODES, fraction=0.5))
    for utype in ('au', 'eu'):
        assert results['more_than_k'][utype]['stats'] is None
        assert results['more_than_k'][utype]['diagnostics']['n_evaluated'] == 0
        assert results['all'][utype]['stats'] is not None
