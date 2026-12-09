"""What the attribution tests measure on the teacher (Sec. 4.3; §4.4 for a Bayesian teacher).

A GCN teacher's uncertainty is the entropy of its prediction (Eq. 6), for AU and EU targets alike, and
Tables 2 and 3 report its absolute drop. A Bayesian teacher has separate AU and EU (Depeweg, §4.4): AU targets
are graded on its AU and EU targets on its EU, and Tables 6 and 7 report the relative drop, because the two
are on different scales. The formulas are in ``gpn/nn/uncertainty.py``.
"""
from typing import Any, Dict

import numpy as np
from torch import Tensor

from gpn.models import BayesianGCN
from gpn.nn import teacher_entropy
from graphuat.metrics import paired_improvement


def is_bayesian(teacher) -> bool:
    return isinstance(teacher, BayesianGCN)


def teacher_uncertainty(teacher, prediction, utype: str) -> Tensor:
    """The teacher's uncertainty of every node ``[N]`` that a ``utype`` ('au' or 'eu') attribution is graded on."""
    if utype not in ('au', 'eu'):
        raise ValueError(f"utype must be 'au' or 'eu', got {utype!r}")
    if is_bayesian(teacher):
        return (prediction.network_aleatoric_uncertainty if utype == 'au'
                else prediction.network_epistemic_uncertainty)
    return teacher_entropy(prediction.soft)


def improvement_statistics(teacher, u: np.ndarray, u_top: np.ndarray, u_random: np.ndarray) -> Dict[str, Any]:
    """The table's statistics under ``stats``: the absolute drop for a GCN teacher (Tables 2, 3), the relative
    drop for a Bayesian one (Tables 6, 7), whose absolute statistics are kept under ``stats_absolute``."""
    if not is_bayesian(teacher):
        return {'stats': paired_improvement(u, u_top, u_random)}
    return {'metric': 'relative',
            'stats': paired_improvement(u, u_top, u_random, relative=True),
            'stats_absolute': paired_improvement(u, u_top, u_random)}


def decomposition(teacher, prediction, nodes: Tensor) -> Dict[str, Any]:
    """A Bayesian teacher's TU, AU and EU at ``nodes``, before any intervention (Table 5). Empty otherwise."""
    if not is_bayesian(teacher):
        return {}
    index = nodes.to(prediction.soft.device)
    return {f'teacher_{name}': getattr(prediction, f'network_{field}_uncertainty')[index].cpu().tolist()
            for name, field in (('tu', 'total'), ('au', 'aleatoric'), ('eu', 'epistemic'))}
