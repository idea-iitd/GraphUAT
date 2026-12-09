"""Collect alignment results over runs, with the collapse rule.

A collapsed run, whose fidelity is more than ``COLLAPSE_MARGIN`` below its dataset's median, is an
outlier seed: it is excluded and replaced with an extra seed. If most runs of a dataset collapse,
the dataset is flagged instead, because that is not a bad seed.
"""
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple

import numpy as np

COLLAPSE_MARGIN = 0.15

# paper order and display names
DATASETS = {
    'CoraML': 'CoraML', 'CiteSeer': 'CiteSeer', 'AmazonPhotos': 'Amazon-P', 'AmazonComputers': 'Amazon-C',
    'PubMed': 'PubMed', 'CoauthorCS': 'Coauthor-CS', 'CoauthorPhysics': 'Coauthor-P', 'TAGCora': 'TAGCora',
    'ogbn-arxiv': 'ogbn-arxiv',
}


class DatasetResult(NamedTuple):
    runs: List[str]
    collapsed: List[str]
    healthy: List[Dict[str, Any]]
    healthy_dirs: List[Path]

    @property
    def mostly_collapsed(self) -> bool:
        return 2 * len(self.healthy) <= len(self.runs)

    def mean(self, key: str, source: str = 'all_nodes') -> float:
        return float(np.mean([m[source][key] if source else m[key] for m in self.healthy]))

    def std(self, key: str, source: str = 'all_nodes') -> float:
        return float(np.std([m[source][key] if source else m[key] for m in self.healthy]))

    def max(self, key: str, source: str = 'all_nodes') -> float:
        return float(np.max([m[source][key] for m in self.healthy]))


def collect(run_root: str = 'runs', teacher: str = 'GCN') -> Dict[str, DatasetResult]:
    """Alignment of every run with the given teacher, per dataset, with the collapse rule applied."""
    found = defaultdict(list)
    for path in sorted(Path(run_root).glob(f'*/{teacher}/*/metrics.json')):
        found[path.parts[-4]].append((path.parent, json.loads(path.read_text())))

    results = {}
    for dataset, runs in found.items():
        median = np.median([m['all_nodes']['fidelity'] for _, m in runs])
        keep = [(run, m) for run, m in runs if m['all_nodes']['fidelity'] >= median - COLLAPSE_MARGIN]
        results[dataset] = DatasetResult(
            runs=[run.name for run, _ in runs],
            collapsed=[run.name for run, m in runs if (run, m) not in keep],
            healthy=[m for _, m in keep],
            healthy_dirs=[run for run, _ in keep])
    return results


class AttributionResult(NamedTuple):
    """One attribution table's results for a dataset, over its healthy runs."""
    runs: List[Dict[str, Any]]
    missing: List[str]

    def mean(self, utype: str, key: str, section: str = 'stats') -> float:
        return float(np.mean([r[utype][section][key] for r in self.runs]))

    def max(self, utype: str, key: str) -> float:
        return float(np.max([r[utype]['stats'][key] for r in self.runs]))


def collect_attribution(
        results: Dict[str, DatasetResult],
        filename: str,
        k: Callable[[str], int]) -> Dict[str, AttributionResult]:
    """Load ``attribution/<filename>`` of every healthy run. Collapsed runs are left out, as in Table 1b.

    ``{k}`` in ``filename`` is filled per dataset with ``k(dataset)``, e.g. the configured k. A run whose
    statistics are missing for a type (too few nodes to test) is listed as missing, not averaged.
    """
    collected = {}
    for dataset, result in results.items():
        runs, missing = [], []
        name = filename.format(k=k(dataset))
        for run_dir in result.healthy_dirs:
            path = run_dir / 'attribution' / name
            if not path.exists():
                missing.append(run_dir.name)
                continue
            run = json.loads(path.read_text())
            if any(run[utype]['stats'] is None for utype in ('au', 'eu') if utype in run):
                missing.append(f'{run_dir.name} (too few nodes)')
                continue
            runs.append(run)
        if runs:
            collected[dataset] = AttributionResult(runs, missing)
    return collected
