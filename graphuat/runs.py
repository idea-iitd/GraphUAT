"""Run directories: one teacher and the student distilled from it.

A run lives in ``<run_root>/<dataset>/<teacher>/seed<S>_init<I>[_<tag>]/``::

    config.yaml       teacher and student configuration, all a run needs to be loaded
    teacher_soft.pt   the teacher's probabilities for every node, the student's target
    models/           checkpoints with a TinyDB index private to this run
    metrics.json      alignment metrics

gpn's checkpoint lookup matches on subsets of the configuration and skips training on a hit.
Giving every run its own index means that a lookup can't reach another experiment's model.
"""
import copy
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
import yaml
from torch_geometric.data import Data

from gpn.experiments import TransductiveExperiment
from gpn.models import BayesianGCN, Model
from gpn.utils import split_hash
from gpn.utils.config import configs_from_dict

from .metrics import alignment_metrics, uncertainty_alignment

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / 'configs'
TEACHER_CACHE = 'teacher_soft.pt'
CONFIG_FILE = 'config.yaml'
METRICS_FILE = 'metrics.json'
# teacher model name -> its base configuration in configs/
TEACHERS = {'GCN': 'teacher.yaml', 'BayesianGCN': 'teacher_bgcn.yaml'}

PathLike = Union[str, Path]


class Run(NamedTuple):
    """A loaded run. Models are in eval mode, on the CPU."""
    data: Data
    teacher: Model
    student: Model
    config: Dict[str, Any]


def _read_yaml(path: Path) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``update`` into a copy of ``base``."""
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _apply_override(config: Dict[str, Any], assignment: str) -> None:
    """Apply one ``teacher.model.dropout_prob=0.5``-style assignment in place."""
    key, separator, raw = assignment.partition('=')
    parts = key.split('.')
    if not separator or len(parts) != 3 or parts[0] not in ('teacher', 'student'):
        raise ValueError(f'expected <teacher|student>.<section>.<key>=<value>, got {assignment!r}')

    value = yaml.safe_load(raw)
    # YAML reads 1e-3 as a string
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            pass
    config[parts[0]][parts[1]][parts[2]] = value


def build_config(
        dataset: str,
        seed: int = 123,
        init_no: int = 1,
        data_root: Optional[str] = None,
        overrides: Optional[List[str]] = None,
        teacher: str = 'GCN') -> Dict[str, Any]:
    """Assemble the teacher and student configuration of a run from ``configs/``."""
    if teacher not in TEACHERS:
        raise ValueError(f'unknown teacher {teacher!r}, expected one of {sorted(TEACHERS)}')
    dataset_file = CONFIG_DIR / 'datasets' / f'{dataset}.yaml'
    if not dataset_file.exists():
        available = sorted(p.stem for p in (CONFIG_DIR / 'datasets').glob('*.yaml'))
        raise ValueError(f'unknown dataset {dataset!r}, expected one of {available}')
    dataset_config = _read_yaml(dataset_file)

    config = {}
    for role, base in (('teacher', TEACHERS[teacher]), ('student', 'student.yaml')):
        role_config = _merge(_read_yaml(CONFIG_DIR / base), {'data': dataset_config['data']})
        role_config = _merge(role_config, dataset_config.get(role, {}))
        role_config = _merge(role_config, {'model': {'seed': seed, 'init_no': init_no}})
        if data_root is not None:
            role_config['data']['root'] = data_root
        config[role] = role_config

    for assignment in overrides or []:
        _apply_override(config, assignment)

    # the student's receptive field follows the teacher's
    num_layers = config['teacher']['model']['num_layers']
    config['student']['model'].update(K=num_layers, num_layers=num_layers)

    return config


def run_directory(
        run_root: PathLike,
        config: Dict[str, Any],
        tag: Optional[str] = None) -> Path:
    teacher = config['teacher']
    name = f"seed{teacher['model']['seed']}_init{teacher['model']['init_no']}"
    return (Path(run_root) / teacher['data']['dataset'] / teacher['model']['model_name']
            / (f'{name}_{tag}' if tag else name))


def find_runs(
        run_root: PathLike,
        dataset: str,
        seed: int = 123,
        init_nos: Optional[List[int]] = None,
        tag: Optional[str] = None,
        teacher: str = 'GCN') -> List[Path]:
    """Run directories of a dataset, seed and teacher: the given inits, or by default every evaluated run."""
    if init_nos is not None:
        return [run_directory(run_root, build_config(dataset, seed, i, teacher=teacher), tag) for i in init_nos]
    teacher_dir = run_directory(run_root, build_config(dataset, seed, 1, teacher=teacher)).parent
    if not teacher_dir.exists():
        return []
    name = re.compile(rf'seed{seed}_init\d+' + (f'_{re.escape(tag)}' if tag else ''))
    return sorted(p for p in teacher_dir.iterdir() if name.fullmatch(p.name) and (p / METRICS_FILE).exists())


def _experiment(
        run_dir: Path,
        role_config: Dict[str, Any],
        job: str,
        gpu: Union[int, bool]) -> TransductiveExperiment:
    role_config = copy.deepcopy(role_config)
    role_config['run'].update(job=job, gpu=gpu, experiment_directory=str(run_dir))
    if role_config['model']['model_name'] == 'GPN':
        # resolved here, not stored, so that a run directory can be moved
        role_config['model']['distill_teacher_path'] = str(run_dir / TEACHER_CACHE)
    return TransductiveExperiment(*configs_from_dict(role_config))


def train_teacher(
        config: Dict[str, Any],
        run_dir: PathLike,
        gpu: Union[int, bool] = False,
        overwrite: bool = False) -> Dict[str, Any]:
    """Train the teacher, cache its predictions and start a new run directory."""
    run_dir = Path(run_dir)
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f'{run_dir} exists. Pass overwrite to replace the whole run.')
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    with open(run_dir / CONFIG_FILE, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, sort_keys=False)

    experiment = _experiment(run_dir, config['teacher'], 'train', gpu)
    results = experiment.run()
    _export_teacher_cache(experiment, run_dir)

    return results


def fix_teacher_samples(teacher: Model) -> None:
    """Give a Bayesian teacher its fixed weight samples. Other teachers are deterministic already."""
    if not isinstance(teacher, BayesianGCN):
        return
    params = teacher.params
    if params.bayesian_eval_samples is None or params.bayesian_eval_seed is None:
        raise ValueError('a BayesianGCN teacher needs bayesian_eval_samples and bayesian_eval_seed')
    teacher.fix_samples(params.bayesian_eval_samples, params.bayesian_eval_seed)


def _export_teacher_cache(experiment: TransductiveExperiment, run_dir: Path) -> None:
    teacher = experiment.model
    data = experiment.dataset.train_dataset[0]
    teacher.eval()
    fix_teacher_samples(teacher)
    with torch.no_grad():
        teacher_soft = teacher(data).soft.detach().cpu()

    torch.save({
        'teacher_soft': teacher_soft,
        'num_mp_layers': teacher.num_mp_layers,
        'meta': {
            'data': experiment.data_cfg.to_dict(),
            'seed': experiment.model_cfg.seed,
            'init_no': experiment.model_cfg.init_no,
            'split_hash': split_hash(data),
        },
    }, run_dir / TEACHER_CACHE)


def _student_store(run_dir: Path, config: Dict[str, Any]) -> Tuple[Path, Path]:
    experiment_name = config['student']['run']['experiment_name']
    store = run_dir / experiment_name
    return store / 'GPN', store / 'GPN.json'


def train_student(
        run_dir: PathLike,
        gpu: Union[int, bool] = False,
        overrides: Optional[List[str]] = None,
        overwrite: bool = False) -> Dict[str, Any]:
    """Distill a student from the teacher of an existing run."""
    run_dir = Path(run_dir)
    config = _read_yaml(run_dir / CONFIG_FILE)

    # TinyDB creates the index on its first lookup, so an index can exist without any model
    checkpoints, index = _student_store(run_dir, config)
    if any(checkpoints.glob('*/model_*.pt')) and not overwrite:
        raise FileExistsError(f'{checkpoints} holds a checkpoint: this run already has a student.')
    shutil.rmtree(checkpoints, ignore_errors=True)
    index.unlink(missing_ok=True)

    for assignment in overrides or []:
        if not assignment.startswith('student.'):
            raise ValueError(f'only student settings can change after the teacher: {assignment!r}')
        _apply_override(config, assignment)

    with open(run_dir / CONFIG_FILE, 'w', encoding='utf-8') as f:
        yaml.safe_dump(config, f, sort_keys=False)

    return _experiment(run_dir, config['student'], 'train', gpu).run()


def load_run(run_dir: PathLike, data_root: Optional[str] = None) -> Run:
    """Load the teacher and student of a run. Raises if either has no checkpoint."""
    run_dir = Path(run_dir)
    config = _read_yaml(run_dir / CONFIG_FILE)

    if data_root is not None:
        for role in ('teacher', 'student'):
            config[role]['data']['root'] = data_root

    teacher_experiment = _experiment(run_dir, config['teacher'], 'evaluate', False)
    student_experiment = _experiment(run_dir, config['student'], 'evaluate', False)

    teacher, student = teacher_experiment.model, student_experiment.model
    teacher.eval()
    student.eval()
    fix_teacher_samples(teacher)

    return Run(teacher_experiment.dataset.train_dataset[0], teacher, student, config)


def evaluate_run(run_dir: PathLike, data_root: Optional[str] = None) -> Dict[str, Any]:
    """Compute alignment on all nodes and on the test mask, and write ``metrics.json``."""
    run_dir = Path(run_dir)
    run = load_run(run_dir, data_root=data_root)

    with torch.no_grad():
        teacher, student = run.teacher(run.data), run.student(run.data)

    test_mask = run.data.test_mask
    metrics = {
        'all_nodes': alignment_metrics(teacher.soft, student.soft),
        'test_nodes': alignment_metrics(teacher.soft, student.soft, test_mask),
        # gold labels appear here for reporting only
        'teacher_test_accuracy': float((teacher.hard[test_mask] == run.data.y[test_mask]).float().mean()),
        'student_test_accuracy': float((student.hard[test_mask] == run.data.y[test_mask]).float().mean()),
    }
    if isinstance(run.teacher, BayesianGCN):
        # the student's network-level AU and EU against the teacher's Depeweg AU and EU (diagnostic)
        metrics['depeweg'] = {'all_nodes': uncertainty_alignment(teacher, student),
                              'test_nodes': uncertainty_alignment(teacher, student, test_mask)}

    with open(run_dir / METRICS_FILE, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    return metrics
