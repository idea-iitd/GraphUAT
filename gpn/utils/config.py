from typing import Union, List, Tuple, Optional
import attr
from .object import HalfFrozenObject


# attrs ignores a validator's return value, so these raise. Upstream's lambdas returned
# a bool and validated nothing: a misspelled value passed silently.
def _one_of(*choices):
    def validate(_, attribute, value):
        if value not in choices:
            raise ValueError(f'{attribute.name} must be one of {choices}, got {value!r}')
    return validate


def _positive_or_none(_, attribute, value):
    if value is not None and value <= 0:
        raise ValueError(f'{attribute.name} must be positive, got {value!r}')


def _unit_interval(_, attribute, value):
    if not 0.0 <= value <= 1.0:
        raise ValueError(f'{attribute.name} must be in [0, 1], got {value!r}')


def _gpu(_, attribute, value):
    if value is not None and value is not False and (not isinstance(value, int) or value < 0):
        raise ValueError(f'{attribute.name} must be a device index or False, got {value!r}')


@attr.s(frozen=True)
class RunConfiguration(HalfFrozenObject):
    """object specifying possible job configurations"""

    # experiment name (relevant for saving/loading trained models)
    experiment_name: str = attr.ib(default=None)

    # experiment-name for evaluation
    eval_experiment_name: str = attr.ib(default=None)

    # root directory to save/load models to/from
    experiment_directory: str = attr.ib(default=None)

    # "train" trains and evaluates, "evaluate" only loads and evaluates
    job: str = attr.ib(default=None, validator=_one_of('train', 'evaluate', None))

    # save-flag
    save_model: bool = attr.ib(default=None)

    # gpu
    gpu: int = attr.ib(default=None, validator=_gpu)

    # flag for logging training progress and metrics
    log: bool = attr.ib(default=True)


@attr.s(frozen=True)
class DataConfiguration(HalfFrozenObject):
    """object specifying possible dataset configurations"""

    # sparseness
    to_sparse: bool = attr.ib(default=False)

    # ranomness
    split_no: int = attr.ib(default=None, validator=_positive_or_none)

    # dataset parameters
    dataset: str = attr.ib(default=None)
    root: str = attr.ib(default=None)
    split: str = attr.ib(default=None, validator=_one_of('public', 'random', None))
    # note that either the num-examples for the size values
    # must be specified, but not both at the same time!
    train_samples_per_class: Union[int, float] = attr.ib(default=None)
    val_samples_per_class: Union[int, float] = attr.ib(default=None)
    test_samples_per_class: Union[int, float] = attr.ib(default=None)
    train_size: float = attr.ib(default=None)
    val_size: float = attr.ib(default=None)
    test_size: float = attr.ib(default=None)


@attr.s(frozen=True)
class ModelConfiguration(HalfFrozenObject):
    """object specifying possible model configurations"""

    # model name
    model_name: str = attr.ib(default=None, validator=_one_of('GCN', 'GPN', 'BayesianGCN', None))
    # randomness
    seed: int = attr.ib(default=None, validator=_positive_or_none)
    init_no: int = attr.ib(default=None, validator=_positive_or_none)

    # default parameters
    num_classes: int = attr.ib(default=None)
    dim_features: int = attr.ib(default=None)
    dim_hidden: Union[int, List[int]] = attr.ib(default=None)
    dropout_prob: float = attr.ib(default=None)
    dropout_prob_adj: float = attr.ib(default=0.0)
    # mainly relevant for ogbn-arxiv
    batch_norm: bool = attr.ib(default=None)

    # for deeper networks
    num_layers: int = attr.ib(default=None)

    # diffusion
    K: int = attr.ib(default=None)
    alpha_teleport: float = attr.ib(default=None)
    add_self_loops: bool = attr.ib(default=None)

    # PostNet / NormalizingFlows
    radial_layers: int = attr.ib(default=None)
    maf_layers: int = attr.ib(default=None)
    gaussian_layers: int = attr.ib(default=None)
    dim_latent: int = attr.ib(default=None)
    alpha_evidence_scale: Union[int, str] = attr.ib(default=None)
    factor_flow_lr: float = attr.ib(default=None)
    flow_weight_decay: float = attr.ib(default=None)
    use_batched_flow: bool = attr.ib(default=None) 
    pre_train_mode: str = attr.ib(default=None, validator=_one_of('encoder', 'flow', None))

    # loss reduction
    loss_reduction: str = attr.ib(default=None, validator=_one_of('sum', 'mean', None))

    # BayesianGCN
    bayesian_samples: int = attr.ib(default=None)
    pi: float = attr.ib(default=None)
    sigma_1: float = attr.ib(default=None)
    sigma_2: float = attr.ib(default=None)
    # fixed weight samples for every measurement after training; not part of the model's identity
    bayesian_eval_samples: int = attr.ib(default=None, validator=_positive_or_none)
    bayesian_eval_seed: int = attr.ib(default=None)

    # distillation (Sec. 3.2): (1 - omega) UCE - lambda_reg H[Dir] + omega KL. lambda_reg is App. G.2's value.
    # UCE - 1e-4 H + KL equals omega=0.5, lambda_reg=5e-5 up to a factor of 2.
    distill_teacher_path: Optional[str] = attr.ib(default=None)
    omega: float = attr.ib(default=0.5, validator=_unit_interval)
    lambda_reg: float = attr.ib(default=1e-4)

    def default_ignore(self) -> List[str]:
        """define default attributes to ignore when loading/storing models
        """

        # init_no only picks the file name. The teacher path is where the run lives right now,
        # not an identity: including it would orphan a student whenever a run directory moves.
        # How a Bayesian teacher is evaluated doesn't change which model was trained.
        ignore = ['init_no', 'distill_teacher_path', 'bayesian_eval_samples', 'bayesian_eval_seed']

        for i in ignore:
            assert hasattr(self, i)

        return ignore


@attr.s(frozen=True)
class TrainingConfiguration(HalfFrozenObject):
    """object specifying possible training configurations"""

    lr: float = attr.ib(default=None)
    weight_decay: float = attr.ib(default=None)
    epochs: int = attr.ib(default=None)
    warmup_epochs: int = attr.ib(default=None)
    stopping_mode: str = attr.ib(default=None, validator=_one_of('default', None))
    stopping_patience: int = attr.ib(default=None)
    stopping_restore_best: bool = attr.ib(default=None)
    stopping_metric: str = attr.ib(default=None)
    stopping_minimize: bool = attr.ib(default=None)


def configs_from_dict(d: dict) -> Tuple[RunConfiguration, DataConfiguration, ModelConfiguration, TrainingConfiguration]:
    """utility function converting a dictionary (e.g. coming from a .yaml file) into the corresponding configuration objects

    Args:
        d (dict): dictionary containing all relevant configuration parameters

    Returns:
        Tuple[RunConfiguration, DataConfiguration, ModelConfiguration, TrainingConfiguration]: tuple of corresponding objects for run, data, model, and training configuration
    """
    run = RunConfiguration(**d['run'])
    data = DataConfiguration(**d['data'])
    model = ModelConfiguration(**d['model'])
    training = TrainingConfiguration(**d['training'])

    return run, data, model, training
