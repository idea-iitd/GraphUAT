"""Network uncertainty attribution (Sec. 3.4) and its faithfulness test (Sec. 4.3.2, Table 3).

A neighbour's attribution is the drop in v's network-level AU or EU (Eq. 1, 2) when u is removed from
the student's graph: every edge incident to u is dropped and the student's propagation is re-run, so the
normalisation of the remaining weights changes as it would for a real removal. The
paper's subtraction ``alpha_v - Π_vu · beta_ft(u)`` keeps every other weight and so can only lower v's
evidence; in float64 it never lowered EU for any evaluated node. The candidates are v's K-hop
neighbourhood without v itself.

The test removes, from the teacher's message passing, the neighbours whose removal lowers the student's
u (at most k, largest drop first), and compares with k neighbours drawn uniformly from the same
neighbourhood. A node with no such neighbour has, for the student, no network-level cause
of its uncertainty; it is counted and not evaluated. Table 3 also leaves out nodes with at most k
candidates; a supplementary file keeps them. The teacher's measure is its entropy, or a Bayesian
teacher's AU or EU (Table 7; ``graphuat.attribution.teacher``).
No step reads gold labels.

Per run, results go to ``<run>/attribution/``::

    network_scores.pt         stage A: uncertain nodes, candidates and scores, for AU and EU
    network_k<k>.json         stage B, Table 3: nodes with more than k candidates
    network_all_k<k>.json     stage B, every uncertain node
"""
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
import torch
from torch import Tensor
from torch_geometric.data import Data

from gpn.models import GPN, Model
from gpn.nn import dirichlet_uncertainty_terms
from graphuat.attribution.feature import FEATURE_CHUNK, OUTPUT_DIR, UTYPES, _device, select_nodes
from graphuat.attribution.settings import load_block
from graphuat.attribution.teacher import decomposition, improvement_statistics, teacher_uncertainty
from graphuat.runs import load_run

SCORES_FILE = 'network_scores.pt'
STEM = 'network'
SELECTIONS = {'more_than_k': '{stem}_k{k}.json', 'all': '{stem}_all_k{k}.json'}
SCORE = 'true_removal'

PathLike = Union[str, Path]


@dataclass(frozen=True)
class NetworkSettings:
    k: int = 10                   # at most this many neighbours removed per node
    fraction: float = 0.25        # top fraction of test nodes: the uncertain set
    max_uncertain: int = 1000     # cap on the uncertain set
    seed: int = 7                 # draws the random-k neighbours

    # stage A, the score cache, depends only on these
    def explanation_key(self) -> Dict[str, Any]:
        return {'fraction': self.fraction, 'max_uncertain': self.max_uncertain, 'score': SCORE, 'dtype': 'float64'}


def load_settings(dataset: str, **overrides: Any) -> NetworkSettings:
    """``configs/attribution.yaml``, then the dataset's ``attribution.network`` block, then ``overrides``."""
    return load_block(NetworkSettings, 'network', dataset, **overrides)


# --------------------------------------------------------------------------------------------
# stage A: the student's scores


def _edge_index(data: Data) -> Tensor:
    if getattr(data, 'edge_index', None) is None:
        raise ValueError('network attribution needs data.edge_index')
    return data.edge_index


def uncertainty(alpha: Tensor, utype: str) -> Tensor:
    """Network-level AU (Eq. 1) or EU (Eq. 2) of each row of ``alpha``."""
    _, aleatoric, epistemic = dirichlet_uncertainty_terms(alpha)
    return aleatoric if utype == 'au' else epistemic


def neighbourhoods(edge_index: Tensor, nodes: Tensor, num_nodes: int, hops: int) -> List[Tensor]:
    """Each node's ``hops``-hop neighbourhood, without the node itself."""
    ei = edge_index.cpu().numpy()
    adjacency = sp.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(num_nodes, num_nodes))
    adjacency = (adjacency + sp.identity(num_nodes, format='csr')).astype(bool).astype(np.float64)
    reach = adjacency[nodes.numpy()]
    for _ in range(hops - 1):
        reach = (reach @ adjacency).astype(bool).astype(np.float64)
    reach = reach.tocsr()
    out = []
    for i, v in enumerate(nodes.tolist()):
        row = np.sort(reach.indices[reach.indptr[i]:reach.indptr[i + 1]])
        out.append(torch.from_numpy(row[row != v]).long())
    return out


@torch.no_grad()
def student_evidence(student: GPN, data: Data) -> Tuple[Tensor, Tensor]:
    """Feature evidence ``beta_ft`` (float64) and network-level ``alpha`` (float64) of every node.

    The feature path runs as in ``GPN.forward``; the propagation runs in float64. EU is about
    (C-1)/(2·alpha_0), with alpha_0 in the thousands, so one neighbour changes it by less than float32
    resolves (in float32, two scorings of the same CoraML student disagreed on 167 of 301 top-10 sets).
    """
    student.eval()
    # in chunks: the batched flow allocates N x C x D x D (6.5 GB at once on ogbn-arxiv)
    beta_ft = torch.cat([student.feature_path(part)[3] for part in data.x.split(FEATURE_CHUNK)]).double()
    alpha = 1.0 + student.propagation(beta_ft, _edge_index(data))
    return beta_ft, alpha


@torch.no_grad()
def removal_scores(propagation: torch.nn.Module, beta_ft: Tensor, edge_index: Tensor,
                   targets: Dict[str, Tensor], candidates: Dict[str, List[Tensor]]) -> Dict[str, List[Tensor]]:
    """``u(v) - u(v without u)`` for each target v and candidate u, per uncertainty type.

    "Without u": every edge incident to u is dropped and the student's own propagation re-run, once per
    distinct candidate. A positive score means removing u lowers v's uncertainty.
    """
    device = beta_ft.device
    base = 1.0 + propagation(beta_ft, edge_index)
    u_base = {utype: uncertainty(base, utype) for utype in targets}
    pairs = {}
    for utype, nodes in targets.items():
        sizes = torch.tensor([c.numel() for c in candidates[utype]], dtype=torch.long)
        flat_u = torch.cat(candidates[utype]) if candidates[utype] else torch.empty(0, dtype=torch.long)
        flat_v = torch.repeat_interleave(nodes, sizes)
        order = torch.argsort(flat_u, stable=True)
        unique, counts = torch.unique_consecutive(flat_u[order], return_counts=True)
        starts = torch.cumsum(counts, 0) - counts
        segment = {u: (int(s), int(c)) for u, s, c in zip(unique.tolist(), starts.tolist(), counts.tolist())}
        pairs[utype] = (flat_v.to(device), order.to(device), segment, sizes,
                        torch.empty(flat_u.numel(), dtype=torch.float64, device=device))
    source, target = edge_index
    for u in sorted(set().union(*(p[2] for p in pairs.values()))):
        alpha = 1.0 + propagation(beta_ft, edge_index[:, (source != u) & (target != u)])
        for utype, (flat_v, order, segment, _, scores) in pairs.items():
            if u in segment:
                start, count = segment[u]
                index = order[start:start + count]
                v = flat_v[index]
                scores[index] = u_base[utype][v] - uncertainty(alpha[v], utype)
    return {utype: list(scores.cpu().split(sizes.tolist())) for utype, (_, _, _, sizes, scores) in pairs.items()}


def explain(student: GPN, data: Data, settings: NetworkSettings) -> Dict[str, Any]:
    """Stage A for one student: uncertain nodes, their candidate neighbours and scores, for AU and EU."""

    beta_ft, alpha = student_evidence(student, data)
    edge_index = _edge_index(data)
    test_mask = data.test_mask.cpu()
    u = {utype: uncertainty(alpha, utype).cpu() for utype in UTYPES}
    targets = {utype: select_nodes(u[utype], test_mask, settings.fraction, settings.max_uncertain)
               for utype in UTYPES}
    candidates = {utype: neighbourhoods(edge_index, nodes, data.num_nodes, student.params.K)
                  for utype, nodes in targets.items()}
    scores = removal_scores(student.propagation, beta_ft, edge_index, targets, candidates)
    explanation = {'settings': settings.explanation_key()}
    for utype in UTYPES:
        explanation[utype] = {'u': u[utype], 'uncertain': targets[utype], 'candidates': candidates[utype],
                              'scores': scores[utype]}
    return explanation


# --------------------------------------------------------------------------------------------
# stage B: neighbour removal, measured on the teacher


def top_sets(candidates: List[Tensor], scores: List[Tensor], k: int) -> List[Tensor]:
    """Each node's candidates with a positive score, largest first, at most k. Empty if none."""
    if k < 1:
        raise ValueError(f'k must be positive, got {k}')
    sets = []
    for cand, score in zip(candidates, scores):
        positive = (score > 0).nonzero(as_tuple=True)[0]
        order = positive[torch.argsort(score[positive], descending=True, stable=True)]
        sets.append(cand[order[:k]])
    return sets


def random_sets(candidates: List[Tensor], k: int, generator: torch.Generator) -> List[Tensor]:
    """k candidates drawn uniformly without replacement per node (all of them if it has at most k)."""
    if k < 1:
        raise ValueError(f'k must be positive, got {k}')
    return [cand[torch.randperm(cand.numel(), generator=generator)[:min(k, cand.numel())]] for cand in candidates]


def removal_sets(candidates: List[Tensor], scores: List[Tensor], k: int,
                 generator: torch.Generator) -> Tuple[List[Tensor], List[Tensor]]:
    """Each node's attributed neighbours (``top_sets``), and k neighbours drawn uniformly from its candidates."""
    return top_sets(candidates, scores, k), random_sets(candidates, k, generator)


@torch.no_grad()
def teacher_uncertainty_after_removal(teacher: Model, data: Data, nodes: Tensor,
                                      removed: List[Tensor], utype: str) -> Tensor:
    """Teacher uncertainty (for ``utype`` targets) of each node after removing its own set of nodes from
    message passing.

    Every edge incident to a removed node is dropped. For any other node this gives the same output as
    deleting the removed nodes. One full forward per node, so that results don't interact.
    """
    edge_index = _edge_index(data)
    source, target = edge_index
    masked = data.clone()
    u = torch.empty(nodes.numel())
    ban = torch.zeros(data.num_nodes, dtype=torch.bool, device=edge_index.device)
    for i, (node, drop) in enumerate(zip(nodes.tolist(), removed)):
        drop = drop.to(edge_index.device)
        ban[drop] = True
        masked.edge_index = edge_index[:, ~(ban[source] | ban[target])]
        u[i] = teacher_uncertainty(teacher, teacher(masked), utype)[node].item()
        ban[drop] = False
    return u


def _diagnostics(e: Dict[str, Any], structural: Tensor, index: Tensor, top: List[Tensor],
                 random: List[Tensor], k: int, n_test: int) -> Dict[str, Any]:
    sizes = torch.tensor([c.numel() for c in e['candidates']], dtype=torch.float)
    chosen = index.tolist()
    overlap = [len(set(top[i].tolist()) & set(random[i].tolist())) / top[i].numel() for i in chosen]
    values = torch.cat([e['scores'][i] for i in structural.tolist()]) if structural.numel() else torch.empty(0)
    return {
        'n_test': n_test, 'n_uncertain': int(e['uncertain'].numel()),
        'n_at_most_k': int((sizes <= k).sum()),
        # passed the candidate filter of the selection, but no neighbour's removal lowers the student's u
        'n_no_positive': int(structural.numel() - index.numel()),
        'n_evaluated': len(chosen),
        'median_candidates': float(sizes.median()) if sizes.numel() else 0.0,
        'mean_removed_top': sum(top[i].numel() for i in chosen) / max(1, len(chosen)),
        'mean_overlap_top_random': sum(overlap) / max(1, len(overlap)),
        'share_positive_scores': float((values > 0).float().mean()) if values.numel() else 0.0,
    }


def evaluate(teacher: Model, data: Data, explanation: Dict[str, Any],
             settings: NetworkSettings) -> Dict[str, Dict[str, Any]]:
    """Stage B: remove neighbours, measure the teacher, and compute the Table 3 statistics.

    Returns:
        ``{selection: result}`` for each selection in ``SELECTIONS``: ``more_than_k`` (Table 3: nodes with
        more than k candidates) and ``all``; both keep only nodes with at least one positive score. A
        selection with fewer than two nodes has ``stats`` ``None``.
    """

    teacher.eval()
    with torch.no_grad():
        prediction = teacher(data)
    k = settings.k
    n_test = int(data.test_mask.sum())

    results = {name: {'settings': asdict(settings), 'selection': name, 'score': SCORE} for name in SELECTIONS}
    for utype in UTYPES:
        e = explanation[utype]
        u_teacher = teacher_uncertainty(teacher, prediction, utype).cpu()
        nodes, candidates = e['uncertain'], e['candidates']
        # drawn for every uncertain node, so the draw doesn't depend on the scores
        top, random = removal_sets(candidates, e['scores'], k, torch.Generator().manual_seed(settings.seed))
        sizes = torch.tensor([c.numel() for c in candidates])
        has_positive = torch.tensor([t.numel() > 0 for t in top], dtype=torch.bool)
        evaluated = has_positive.nonzero(as_tuple=True)[0]
        u_top, u_random = torch.full((nodes.numel(),), float('nan')), torch.full((nodes.numel(),), float('nan'))
        if evaluated.numel():
            u_top[evaluated] = teacher_uncertainty_after_removal(teacher, data, nodes[evaluated],
                                                                 [top[i] for i in evaluated.tolist()], utype)
            u_random[evaluated] = teacher_uncertainty_after_removal(teacher, data, nodes[evaluated],
                                                                    [random[i] for i in evaluated.tolist()], utype)
        for name in SELECTIONS:
            structural = (sizes > k) if name == 'more_than_k' else torch.ones(nodes.numel(), dtype=torch.bool)
            index = (structural & has_positive).nonzero(as_tuple=True)[0]
            u = u_teacher[nodes[index]]
            # a paired test needs two nodes; with fewer (e.g. CiteSeer at k = 50) there are no statistics
            statistics = (improvement_statistics(teacher, u.numpy(), u_top[index].numpy(), u_random[index].numpy())
                          if index.numel() >= 2 else {'stats': None})
            results[name][utype] = {
                'method': SCORE,
                **statistics,
                'diagnostics': _diagnostics(e, structural.nonzero(as_tuple=True)[0], index, top, random, k, n_test),
                'nodes': nodes[index].tolist(),
                'n_candidates': sizes[index].tolist(),
                'u_student': e['u'][nodes[index]].tolist(),
                'u': u.tolist(), 'u_top': u_top[index].tolist(), 'u_random': u_random[index].tolist(),
                'top': [top[i].tolist() for i in index.tolist()],
                'random': [random[i].tolist() for i in index.tolist()],
                **decomposition(teacher, prediction, nodes[index]),
            }
    return results


# --------------------------------------------------------------------------------------------
# a run


def evaluation_path(run_dir: PathLike, selection: str, k: int) -> Path:
    return Path(run_dir) / OUTPUT_DIR / SELECTIONS[selection].format(stem=STEM, k=k)


def attribute_run(
        run_dir: PathLike,
        settings: NetworkSettings,
        ks: Optional[Sequence[int]] = None,
        gpu: Union[int, bool] = False,
        overwrite: bool = False,
        data_root: Optional[str] = None,
        recompute_scores: bool = False) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Run both stages on one run directory, for each k in ``ks`` (default: ``settings.k``).

    Stage A is cached and reused by every k. ``overwrite`` replaces existing stage B results;
    ``recompute_scores`` also recomputes the stage A cache.
    """

    run_dir = Path(run_dir)
    out_dir = run_dir / OUTPUT_DIR
    ks = list(ks) if ks else [settings.k]
    paths = [evaluation_path(run_dir, name, k) for k in ks for name in SELECTIONS]
    existing = [str(path) for path in paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f'{", ".join(existing)} exist. Pass overwrite to recompute.')

    device = _device(gpu)
    run = load_run(run_dir, data_root=data_root)
    data = run.data.to(device)
    student, teacher = run.student.to(device), run.teacher.to(device)

    cache = out_dir / SCORES_FILE
    explanation = torch.load(cache, weights_only=False) if cache.exists() and not recompute_scores else None
    if explanation is not None and explanation['settings'] != settings.explanation_key():
        raise ValueError(f'{cache} was computed with {explanation["settings"]}, not '
                         f'{settings.explanation_key()}. Pass recompute_scores to recompute it.')
    if explanation is None:
        explanation = explain(student, data, settings)
        out_dir.mkdir(exist_ok=True)
        torch.save(explanation, cache)

    results = {}
    for k in ks:
        results[k] = evaluate(teacher, data, explanation, replace(settings, k=k))
        for name, result in results[k].items():
            with open(evaluation_path(run_dir, name, k), 'w', encoding='utf-8') as f:
                json.dump(result, f)
    return results
