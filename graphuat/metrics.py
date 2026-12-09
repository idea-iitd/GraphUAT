"""Student-teacher alignment (Sec. 4.2, Table 1b) and attribution faithfulness (Sec. 4.3, Tables 2 and 3)."""
from typing import Dict, Optional

import numpy as np
from scipy.stats import spearmanr, ttest_rel
from sklearn.metrics import cohen_kappa_score
from torch import Tensor

from gpn.nn import categorical_kl, teacher_entropy


def alignment_metrics(
        teacher_soft: Tensor,
        student_soft: Tensor,
        mask: Optional[Tensor] = None) -> Dict[str, float]:
    """Compare a teacher's and a student's predictive distributions.

    Args:
        teacher_soft: teacher probabilities ``[N, C]``
        student_soft: student's Dirichlet mean ``[N, C]``
        mask: nodes to evaluate. Defaults to all nodes, the paper's definition.

    Returns:
        Fidelity and its per-node standard deviation, Cohen's kappa, mean KL(student || teacher),
        and Spearman's rho with its p-value between the two entropies.
    """

    if mask is not None:
        teacher_soft, student_soft = teacher_soft[mask], student_soft[mask]

    teacher_hard = teacher_soft.argmax(dim=-1).numpy()
    student_hard = student_soft.argmax(dim=-1).numpy()
    matches = teacher_hard == student_hard
    rho, p_value = spearmanr(teacher_entropy(teacher_soft).numpy(), teacher_entropy(student_soft).numpy())

    return {
        'n_nodes': int(teacher_soft.size(0)),
        'fidelity': float(np.mean(matches)),
        'fidelity_std': float(np.std(matches)),
        'kappa': float(cohen_kappa_score(teacher_hard, student_hard)),
        'kl_student_teacher': float(categorical_kl(student_soft, teacher_soft, reduction='mean')),
        'spearman_rho': float(rho),
        'spearman_p': float(p_value),
    }


def uncertainty_alignment(teacher, student, mask: Optional[Tensor] = None) -> Dict[str, float]:
    """A Bayesian teacher's Depeweg uncertainties against the student's network-level ones (diagnostic, §4.4).

    Args:
        teacher: the teacher's ``Prediction``, with Depeweg ``network_*_uncertainty`` fields
        student: the student's ``Prediction``
        mask: nodes to evaluate. Defaults to all nodes.

    Returns:
        The teacher's mean TU, AU and EU, and Spearman's rho of the student's AU and EU against the teacher's.
    """

    def select(t: Tensor) -> np.ndarray:
        return (t if mask is None else t[mask]).detach().cpu().numpy()

    t_au, t_eu = select(teacher.network_aleatoric_uncertainty), select(teacher.network_epistemic_uncertainty)
    s_au, s_eu = select(student.network_aleatoric_uncertainty), select(student.network_epistemic_uncertainty)
    return {
        'n_nodes': int(t_au.size),
        'teacher_tu': float(select(teacher.network_total_uncertainty).mean()),
        'teacher_au': float(t_au.mean()),
        'teacher_eu': float(t_eu.mean()),
        'spearman_au': float(spearmanr(t_au, s_au)[0]),
        'spearman_eu': float(spearmanr(t_eu, s_eu)[0]),
    }


def paired_improvement(u: np.ndarray, u_top: np.ndarray, u_random: np.ndarray,
                       relative: bool = False) -> Dict[str, float]:
    """Compare the drop in teacher uncertainty after top-k and after random-k interventions, per node.

    Args:
        u: teacher uncertainty before the intervention ``[n]``
        u_top: after intervening on the top-k attributed features or neighbours ``[n]``
        u_random: after intervening on k random ones ``[n]``
        relative: use each node's relative drop ``(u - u') / max(u, 1e-12)`` (Tables 6 and 7) instead of
            the absolute one

    Returns:
        The mean improvement ``u - u'`` for top-k and random-k with their standard errors, the mean
        paired difference delta, the one-sided paired t-test (top-k improves more) and Cohen's
        d_z = mean(delta) / sd(delta). These are the columns of Tables 2 and 3.
    """

    u = np.asarray(u)
    top, random = u - np.asarray(u_top), u - np.asarray(u_random)
    if relative:
        scale = np.maximum(u, 1e-12)
        top, random = top / scale, random / scale
    delta = top - random
    n = delta.size
    t_stat, p_value = ttest_rel(top, random, alternative='greater')

    return {
        'n_nodes': int(n),
        'top': float(top.mean()),
        'top_se': float(top.std(ddof=1) / np.sqrt(n)),
        'random': float(random.mean()),
        'random_se': float(random.std(ddof=1) / np.sqrt(n)),
        'delta': float(delta.mean()),
        't_stat': float(t_stat),
        'p_value': float(p_value),
        'cohens_dz': float(delta.mean() / delta.std(ddof=1)),
    }
