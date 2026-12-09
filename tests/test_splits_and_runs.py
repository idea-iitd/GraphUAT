"""Split determinism, config assembly, and run-directory safety."""
import pytest
import torch
import yaml
from torch_geometric.data import Data

from gpn.data.split import get_idx_split
from gpn.utils import set_seed, split_hash
from graphuat.runs import CONFIG_FILE, build_config, run_directory, train_student, train_teacher


class FakeDataset:
    def __init__(self):
        self.data = Data(x=torch.zeros(400, 2), y=torch.arange(400) % 4)


def draw_split(seed):
    set_seed(seed)
    return get_idx_split(FakeDataset(), split='random', train_samples_per_class=0.5,
                         val_samples_per_class=0.25, test_samples_per_class=0.25).data


def test_same_seed_gives_the_same_split():
    assert split_hash(draw_split(123)) == split_hash(draw_split(123))
    assert split_hash(draw_split(123)) != split_hash(draw_split(124))


def test_paper_split_is_3_3_4_per_class():
    """App. G.2's 3:3:4, as configured for the random-split datasets."""
    from graphuat.runs import build_config

    data_cfg = build_config('CoraML')['teacher']['data']
    for nodes_per_class in (7, 10, 70, 101, 1234):
        dataset = FakeDataset()
        dataset.data = Data(x=torch.zeros(4 * nodes_per_class, 2), y=torch.arange(4 * nodes_per_class) % 4)
        set_seed(1)
        data = get_idx_split(dataset, split='random',
                             train_samples_per_class=data_cfg['train_samples_per_class'],
                             val_samples_per_class=data_cfg['val_samples_per_class'],
                             test_samples_per_class=data_cfg['test_samples_per_class']).data
        train = int(0.3 * nodes_per_class)
        val = (3 * (nodes_per_class - train)) // 7
        assert int(data.train_mask.sum()) == 4 * train
        assert int(data.val_mask.sum()) == 4 * val
        assert int((data.train_mask | data.val_mask | data.test_mask).sum()) == 4 * nodes_per_class


def test_fractions_apply_sequentially():
    data = draw_split(123)
    assert int(data.train_mask.sum()) == 200
    # per class: 100 nodes, 50 to train, then int(0.25 * 50) = 12 to val, then int(0.25 * 38) = 9 to test
    assert int(data.val_mask.sum()) == 48
    assert int(data.test_mask.sum()) == 36
    assert not (data.train_mask & data.val_mask).any()
    assert not (data.val_mask & data.test_mask).any()


@pytest.mark.parametrize('dataset', ['CoraML', 'CiteSeer', 'PubMed', 'AmazonPhotos', 'AmazonComputers',
                                     'CoauthorCS', 'CoauthorPhysics', 'TAGCora', 'ogbn-arxiv'])
def test_every_paper_dataset_has_a_valid_config(dataset):
    from gpn.utils.config import configs_from_dict

    config = build_config(dataset)
    for role in ('teacher', 'student'):
        configs_from_dict(config[role])
    assert config['student']['model']['K'] == config['teacher']['model']['num_layers']
    assert config['student']['model']['omega'] == 0.5
    assert config['student']['model']['lambda_reg'] == 1e-4
    assert config['student']['model']['pre_train_mode'] == 'flow'
    assert config['student']['training']['stopping_metric'] == 'val_CE_teacher'


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match='unknown dataset'):
        build_config('Cora2')


def test_overrides_and_student_follows_teacher_depth():
    config = build_config('CoraML', overrides=['student.model.omega=0.25', 'student.model.lambda_reg=1e-3',
                                                'teacher.model.num_layers=3'])
    assert config['student']['model']['omega'] == 0.25
    assert config['student']['model']['lambda_reg'] == 1e-3
    assert config['student']['model']['K'] == 3


@pytest.mark.parametrize('bad', ['model.omega=0.5', 'teacher.omega=1', 'student.model.omega'])
def test_malformed_overrides_are_rejected(bad):
    with pytest.raises(ValueError):
        build_config('CoraML', overrides=[bad])


def test_run_directory_layout():
    config = build_config('CoraML', seed=7, init_no=3)
    assert str(run_directory('runs', config)) == 'runs/CoraML/GCN/seed7_init3'
    assert str(run_directory('runs', config, 'x')) == 'runs/CoraML/GCN/seed7_init3_x'


def test_existing_run_is_not_overwritten(tmp_path):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    (run_dir / 'keep').write_text('precious')
    with pytest.raises(FileExistsError):
        train_teacher(build_config('CoraML'), run_dir)
    assert (run_dir / 'keep').read_text() == 'precious'


def test_existing_student_is_not_overwritten(tmp_path):
    run_dir = tmp_path / 'run'
    (run_dir / 'models' / 'GPN' / '1').mkdir(parents=True)
    (run_dir / 'models' / 'GPN' / '1' / 'model_1.pt').write_text('weights')
    (run_dir / 'models' / 'GPN.json').write_text('{}')
    with open(run_dir / CONFIG_FILE, 'w', encoding='utf-8') as f:
        yaml.safe_dump(build_config('CoraML'), f)
    with pytest.raises(FileExistsError):
        train_student(run_dir)


def test_failed_student_leaves_no_block(tmp_path):
    """A student that crashed before saving leaves an empty index, which must not block a retry."""
    run_dir = tmp_path / 'run'
    (run_dir / 'models').mkdir(parents=True)
    (run_dir / 'models' / 'GPN.json').write_text('{}')
    with open(run_dir / CONFIG_FILE, 'w', encoding='utf-8') as f:
        yaml.safe_dump(build_config('CoraML'), f)
    # gets past the existence check and fails later, on the missing teacher cache
    with pytest.raises(FileNotFoundError):
        train_student(run_dir)
    assert not (run_dir / 'models' / 'GPN.json').exists()


def test_teacher_settings_cannot_change_after_training(tmp_path):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    with open(run_dir / CONFIG_FILE, 'w', encoding='utf-8') as f:
        yaml.safe_dump(build_config('CoraML'), f)
    with pytest.raises(ValueError, match='only student'):
        train_student(run_dir, overrides=['teacher.model.dim_hidden=128'])


# --------------------------------------------------------------------------------------------
# Bayesian teacher (§4.4)


@pytest.mark.parametrize('dataset', ['CoraML', 'CiteSeer', 'AmazonPhotos', 'PubMed'])
def test_bayesian_teacher_config(dataset):
    from gpn.utils.config import configs_from_dict

    config = build_config(dataset, teacher='BayesianGCN')
    for role in ('teacher', 'student'):
        configs_from_dict(config[role])
    teacher = config['teacher']
    assert teacher['model']['model_name'] == 'BayesianGCN'
    assert teacher['model']['dim_hidden'] == 64 and teacher['model']['num_layers'] == 2  # App. G.2
    assert teacher['model']['bayesian_eval_samples'] == 100
    # same split and student as the GCN runs
    gcn = build_config(dataset)
    assert teacher['data'] == gcn['teacher']['data']
    assert config['student'] == gcn['student']
    assert str(run_directory('runs', config)) == f'runs/{dataset}/BayesianGCN/seed123_init1'


def test_unknown_teacher_is_rejected():
    with pytest.raises(ValueError, match='unknown teacher'):
        build_config('CoraML', teacher='GAT')


def test_collect_keeps_teachers_apart(tmp_path):
    import json
    from graphuat.report import collect

    for teacher, fidelity in (('GCN', 0.9), ('BayesianGCN', 0.5)):
        for init in (1, 2):
            run = tmp_path / 'CoraML' / teacher / f'seed123_init{init}'
            run.mkdir(parents=True)
            (run / 'metrics.json').write_text(json.dumps({'all_nodes': {'fidelity': fidelity}}))

    assert collect(str(tmp_path))['CoraML'].mean('fidelity') == pytest.approx(0.9)
    bayesian = collect(str(tmp_path), 'BayesianGCN')['CoraML']
    assert bayesian.mean('fidelity') == pytest.approx(0.5)
    assert all(d.parent.name == 'BayesianGCN' for d in bayesian.healthy_dirs)
