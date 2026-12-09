"""Feature uncertainty attribution (Sec. 3.3) and its faithfulness test (Sec. 4.3.1, Table 2).

DeepSHAP explains the student's feature-level AU and EU (Eq. 1, 2) of the most uncertain test nodes.
Each node's top-k features are then replaced with those of the most similar certain node of its
feature-level class, and the drop in the teacher's uncertainty (its entropy, Eq. 6, or a Bayesian
teacher's AU or EU, ``graphuat.attribution.teacher``) is compared with replacing k random features. The certain nodes of a class are its DeepSHAP baselines.
No step reads gold labels.

Per run, results go to ``<run>/attribution/``::

    feature_shap.pt             stage A: node sets, baselines and DeepSHAP values, for AU and EU
    feature_<sim>_k<k>.json     stage B: per-node teacher uncertainties and the Table 2 (or 6) statistics
"""
import json
import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import Tensor
from torch_geometric.data import Data

from gpn.models import GPN, FeatureUncertainty, Model
from gpn.nn import dirichlet_uncertainty_terms
from graphuat.attribution.settings import load_block
from graphuat.attribution.teacher import decomposition, improvement_statistics, teacher_uncertainty
from graphuat.runs import load_run

UTYPES = ('au', 'eu')
SIMILARITIES = ('dot', 'cosine')
SHAP_FILE = 'feature_shap.pt'
OUTPUT_DIR = 'attribution'
FEATURE_CHUNK = 8192  # nodes per student forward when scoring all nodes

PathLike = Union[str, Path]


@dataclass(frozen=True)
class FeatureSettings:
    k: int = 100                  # features replaced per node
    fraction: float = 0.25        # top and bottom fraction of test nodes: uncertain and certain
    max_uncertain: int = 1000     # cap on the uncertain set
    max_baselines: int = 1000     # cap on the DeepSHAP baseline set of a class
    seed: int = 7                 # draws the random-k features

    # stage A, the DeepSHAP cache, depends only on these
    def explanation_key(self) -> Dict[str, Any]:
        return {'fraction': self.fraction, 'max_uncertain': self.max_uncertain,
                'max_baselines': self.max_baselines}


def load_settings(dataset: str, **overrides: Any) -> FeatureSettings:
    """``configs/attribution.yaml``, then the dataset's ``attribution.feature`` block, then ``overrides``."""
    return load_block(FeatureSettings, 'feature', dataset, **overrides)


# --------------------------------------------------------------------------------------------
# stage A: node sets and DeepSHAP


def select_nodes(u: Tensor, test_mask: Tensor, fraction: float, cap: int) -> Tensor:
    """Uncertain test nodes by ``u``, sorted globally.

    Returns:
        The top ``fraction`` of test nodes, at most ``cap`` of them, most uncertain first.
    """

    if not 0.0 < fraction <= 1.0:
        raise ValueError(f'fraction must be in (0, 1], got {fraction}')
    test = test_mask.nonzero(as_tuple=True)[0]
    size = max(1, int(fraction * test.numel()))
    order = test[torch.argsort(u[test], descending=True, stable=True)]
    return order[:min(size, cap)]


def baseline_sets(u: Tensor, predicted: Tensor, classes: Tensor, fraction: float, max_size: int) -> Dict[int, Tensor]:
    """The certain nodes of each class: DeepSHAP baselines and donor pool.

    The pool of class ``c`` is every node whose feature-level prediction is ``c``. Its certain set is
    its ``min(max_size, ceil(fraction * pool))`` lowest-uncertainty nodes.
    """

    baselines = {}
    for c in classes.unique().tolist():
        pool = (predicted == c).nonzero(as_tuple=True)[0]
        size = min(max_size, math.ceil(fraction * pool.numel()))
        baselines[c] = pool[torch.argsort(u[pool], stable=True)[:size]]
    return baselines


def deepshap_values(
        wrapper: FeatureUncertainty,
        x: Tensor,
        nodes: Tensor,
        predicted: Tensor,
        baselines: Dict[int, Tensor]) -> Dict[str, Tensor]:
    """DeepSHAP values of ``wrapper`` for ``nodes``, against the baselines of each node's class.

    Returns:
        ``shap`` ``[n, d]`` and, per node, the explainer's ``expected`` value ``E_B[u]`` and the
        additivity ``residual`` ``u(x) - E_B[u] - sum(shap)``, which DeepSHAP leaves nonzero here
        because it has no propagation rules for digamma or the radial flow.
    """

    from shap import DeepExplainer  # slow to import, and only needed here

    shap = torch.zeros(nodes.numel(), x.size(1))
    expected = torch.zeros(nodes.numel())
    for c in predicted[nodes].unique().tolist():
        position = (predicted[nodes] == c).nonzero(as_tuple=True)[0]
        explainer = DeepExplainer(wrapper, x[baselines[c]])
        with warnings.catch_warnings():
            # DeepSHAP warns once per module and op it has no rule for; see the docstring
            warnings.simplefilter('ignore')
            values = explainer.shap_values(x[nodes[position]], check_additivity=False)
        shap[position] = torch.as_tensor(np.asarray(values), dtype=torch.float32).reshape(position.numel(), -1)
        expected[position] = float(np.asarray(explainer.expected_value).ravel()[0])

    with torch.no_grad():
        u = wrapper(x[nodes]).squeeze(-1).cpu()
    return {'shap': shap, 'expected': expected, 'residual': u - expected - shap.sum(dim=1)}


def explain(student: GPN, x: Tensor, test_mask: Tensor, settings: FeatureSettings) -> Dict[str, Any]:
    """Stage A for one student: feature-level uncertainty, node sets, baselines and DeepSHAP, for AU and EU."""

    student.eval()
    with torch.no_grad():
        # in chunks: the batched flow allocates N x C x D x D (6.5 GB at once on ogbn-arxiv)
        chunks = [student.feature_alpha(part) for part in x.split(FEATURE_CHUNK)]
        alpha_features = torch.cat([alpha for alpha, _ in chunks])
        z = torch.cat([latent for _, latent in chunks])
        _, aleatoric, epistemic = dirichlet_uncertainty_terms(alpha_features)
    # the "predicted class" of Sec. 3.3: the student's feature-level prediction
    predicted = alpha_features.argmax(dim=-1)

    explanation = {'settings': settings.explanation_key(), 'predicted': predicted.cpu(), 'z': z.cpu()}
    for utype, u in zip(UTYPES, (aleatoric, epistemic)):
        uncertain = select_nodes(u, test_mask, settings.fraction, settings.max_uncertain)
        baselines = baseline_sets(u, predicted, predicted[uncertain], settings.fraction, settings.max_baselines)
        shap = deepshap_values(FeatureUncertainty(student, utype).eval(), x, uncertain, predicted, baselines)
        explanation[utype] = {
            'u': u.cpu(), 'uncertain': uncertain.cpu(),
            'baselines': {c: idx.cpu() for c, idx in baselines.items()}, **shap,
        }
    return explanation


# --------------------------------------------------------------------------------------------
# stage B: counterfactual substitution, measured on the teacher


def most_similar(z: Tensor, nodes: Tensor, candidates: Tensor, similarity: str) -> Tensor:
    """For each node, the candidate whose latent is most similar, by dot product or cosine."""

    if similarity not in SIMILARITIES:
        raise ValueError(f'similarity must be one of {SIMILARITIES}, got {similarity!r}')
    query, keys = z[nodes], z[candidates]
    if similarity == 'cosine':
        query = torch.nn.functional.normalize(query, dim=-1)
        keys = torch.nn.functional.normalize(keys, dim=-1)
    return candidates[(query @ keys.T).argmax(dim=-1)]


def choose_donors(
        z: Tensor,
        nodes: Tensor,
        predicted: Tensor,
        certain: Dict[int, Tensor],
        similarity: str) -> Tuple[Tensor, Tensor]:
    """Each node's donor: the most similar certain node of its feature-level class.

    ``certain[c]`` is the lowest-uncertainty set of class ``c`` (``baseline_sets``). The nodes being
    substituted are removed from it first: a small class can rank some of them among its most certain,
    and a node would otherwise be its own donor. A node whose class has no other certain node is dropped.

    Returns:
        The donors of the kept nodes, and the boolean mask of kept nodes over ``nodes``.
    """

    donors = torch.full_like(nodes, -1)
    for c in predicted[nodes].unique().tolist():
        position = (predicted[nodes] == c).nonzero(as_tuple=True)[0]
        pool = certain[c][~torch.isin(certain[c], nodes)]
        if pool.numel():
            donors[position] = most_similar(z, nodes[position], pool, similarity)
    kept = donors >= 0
    return donors[kept], kept


def substitute(
        x: Tensor,
        nodes: Tensor,
        shap: Tensor,
        donors: Tensor,
        k: int,
        generator: torch.Generator) -> Dict[str, Tensor]:
    """Feature rows after replacing each node's top-k or k random features with its donor's.

    Top-k are the largest DeepSHAP values: the features that raise uncertainty most.

    Returns:
        ``top`` and ``random``, the new rows ``[n, d]``, and the feature indices each replaced ``[n, k]``.
    """

    num_features = x.size(1)
    if not 0 < k <= num_features:
        raise ValueError(f'k must be in [1, {num_features}], got {k}')
    top_index = shap.topk(k, dim=1).indices
    random_index = torch.stack([torch.randperm(num_features, generator=generator)[:k] for _ in range(nodes.numel())])

    rows = {}
    for name, index in (('top', top_index), ('random', random_index)):
        row = x[nodes].clone()
        index = index.to(x.device)
        row.scatter_(1, index, x[donors].gather(1, index))
        rows[name], rows[f'{name}_index'] = row, index.cpu()
    return rows


@torch.no_grad()
def teacher_uncertainty_after(teacher: Model, data: Data, nodes: Tensor, rows: Tensor, utype: str) -> Tensor:
    """Teacher uncertainty (for ``utype`` targets) of each node after replacing only that node's features.

    One full forward per node, so that a node's result doesn't depend on its neighbours' substitutions.
    """

    data = data.clone()
    x = data.x
    u = torch.empty(nodes.numel())
    for i, node in enumerate(nodes.tolist()):
        original = x[node].clone()
        x[node] = rows[i]
        u[i] = teacher_uncertainty(teacher, teacher(data), utype)[node].item()
        x[node] = original
    return u


def evaluate(
        teacher: Model,
        data: Data,
        explanation: Dict[str, Any],
        settings: FeatureSettings,
        similarity: str) -> Dict[str, Any]:
    """Stage B: substitute, measure the teacher, and compute the Table 2 (or 6) statistics, for AU and EU."""

    device = data.x.device
    teacher.eval()
    with torch.no_grad():
        prediction = teacher(data)
    z, predicted = explanation['z'], explanation['predicted']

    results = {'settings': asdict(settings), 'similarity': similarity}
    for utype in UTYPES:
        e = explanation[utype]
        donors, kept = choose_donors(z, e['uncertain'], predicted, e['baselines'], similarity)
        nodes, shap, residual = e['uncertain'][kept], e['shap'][kept], e['residual'][kept]
        if not nodes.numel():
            raise ValueError(f'{utype}: no uncertain node has a certain node of its class to take features from')
        # the same random features for every similarity, so that variants differ only in the donor
        generator = torch.Generator().manual_seed(settings.seed)
        rows = substitute(data.x, nodes.to(device), shap.to(device), donors.to(device), settings.k, generator)

        u_top = teacher_uncertainty_after(teacher, data, nodes, rows['top'], utype)
        u_random = teacher_uncertainty_after(teacher, data, nodes, rows['random'], utype)
        u = teacher_uncertainty(teacher, prediction, utype).cpu()[nodes]

        x_nodes = data.x[nodes.to(device)]
        changed = {name: (rows[name] != x_nodes).sum(dim=1).float().mean().item() for name in ('top', 'random')}
        relative = (shap.sum(dim=1) / (shap.sum(dim=1) + residual)).median().item()
        results[utype] = {
            **improvement_statistics(teacher, u.numpy(), u_top.numpy(), u_random.numpy()),
            'diagnostics': {
                'n_test': int(data.test_mask.sum()), 'n_uncertain': int(e['uncertain'].numel()),
                'n_without_donor': int((~kept).sum()),
                'baseline_sizes': {str(c): int(idx.numel()) for c, idx in e['baselines'].items()},
                'mean_features_changed_top': changed['top'], 'mean_features_changed_random': changed['random'],
                'median_shap_sum_over_gap': relative,
            },
            'nodes': nodes.tolist(), 'donors': donors.tolist(),
            'u_student': e['u'][nodes].tolist(),
            'u': u.tolist(), 'u_top': u_top.tolist(), 'u_random': u_random.tolist(),
            **decomposition(teacher, prediction, nodes),
        }
    return results


# --------------------------------------------------------------------------------------------
# a run


def _device(gpu: Union[int, bool]) -> torch.device:
    return torch.device(f'cuda:{gpu}') if gpu is not False else torch.device('cpu')


def evaluation_path(run_dir: PathLike, similarity: str, k: int) -> Path:
    return Path(run_dir) / OUTPUT_DIR / f'feature_{similarity}_k{k}.json'


def attribute_run(
        run_dir: PathLike,
        settings: FeatureSettings,
        similarities: Tuple[str, ...] = SIMILARITIES,
        gpu: Union[int, bool] = False,
        overwrite: bool = False,
        data_root: Optional[str] = None,
        recompute_shap: bool = False) -> Dict[str, Dict[str, Any]]:
    """Run both stages on one run directory. Stage A is cached and reused by every similarity and k.

    ``overwrite`` replaces existing stage B results; ``recompute_shap`` also recomputes the stage A cache.
    """

    run_dir = Path(run_dir)
    out_dir = run_dir / OUTPUT_DIR
    targets = {sim: evaluation_path(run_dir, sim, settings.k) for sim in similarities}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f'{", ".join(existing)} exist. Pass overwrite to recompute.')

    device = _device(gpu)
    run = load_run(run_dir, data_root=data_root)
    data = run.data.to(device)
    student, teacher = run.student.to(device), run.teacher.to(device)

    cache = out_dir / SHAP_FILE
    explanation = torch.load(cache, weights_only=False) if cache.exists() and not recompute_shap else None
    if explanation is not None and explanation['settings'] != settings.explanation_key():
        raise ValueError(f'{cache} was computed with {explanation["settings"]}, not '
                         f'{settings.explanation_key()}. Pass recompute_shap to recompute it.')
    if explanation is None:
        explanation = explain(student, data.x, data.test_mask, settings)
        out_dir.mkdir(exist_ok=True)
        torch.save(explanation, cache)

    results = {}
    for sim, path in targets.items():
        results[sim] = evaluate(teacher, data, explanation, settings, sim)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results[sim], f)
    return results
