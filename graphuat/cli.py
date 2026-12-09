"""Arguments shared by the scripts, so that run_distillation.sh can pass the same ones to all three."""
import argparse
from typing import List, Union

from .runs import TEACHERS


def gpu_argument(value: str) -> Union[int, bool]:
    return False if value.lower() in ('cpu', 'false') else int(value)


def add_teacher_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--teacher', choices=sorted(TEACHERS), default='GCN',
                        help='GCN (Tables 1-3) or BayesianGCN (§4.4, Tables 4-7)')


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--dataset', required=True, help='a file name in configs/datasets/')
    add_teacher_argument(parser)
    parser.add_argument('--seed', type=int, default=123, help='also draws the random split')
    parser.add_argument('--init-no', type=int, default=1, help='selects the initial weights')
    parser.add_argument('--run-root', default='runs')
    parser.add_argument('--tag', default=None, help='suffix for the run directory')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--gpu', type=gpu_argument, default=False, help='device index, or cpu')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--omega', type=float, default=None, help='weight of uncertainty alignment')
    parser.add_argument('--lambda-reg', type=float, default=None, help='weight of posterior regularization')
    parser.add_argument('--set', dest='overrides', action='append', default=[],
                        metavar='ROLE.SECTION.KEY=VALUE', help='e.g. teacher.model.dim_hidden=128')


def collect_overrides(args: argparse.Namespace) -> List[str]:
    overrides = list(args.overrides)
    if args.omega is not None:
        overrides.append(f'student.model.omega={args.omega}')
    if args.lambda_reg is not None:
        overrides.append(f'student.model.lambda_reg={args.lambda_reg}')
    return overrides
