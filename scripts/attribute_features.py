#!/usr/bin/env python3
"""Feature uncertainty attribution and its Table 2 evaluation, for the runs of one dataset."""
import argparse
from pathlib import Path

from graphuat.attribution.feature import SIMILARITIES, attribute_run, load_settings
from graphuat.cli import add_teacher_argument, gpu_argument
from graphuat.runs import find_runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, help='a file name in configs/datasets/')
    add_teacher_argument(parser)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--init-no', type=int, nargs='+', default=None,
                        help='inits to attribute; default: every run of the dataset and seed')
    parser.add_argument('--run-root', default='runs')
    parser.add_argument('--tag', default=None, help='suffix of the run directory')
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--gpu', type=gpu_argument, default=False, help='device index, or cpu')
    parser.add_argument('--overwrite', action='store_true', help='replace existing feature_<sim>_k<k>.json')
    parser.add_argument('--recompute-shap', action='store_true',
                        help='also recompute the cached DeepSHAP values (feature_shap.pt)')
    parser.add_argument('-k', type=int, default=None, help='features replaced; default from configs/')
    parser.add_argument('--similarity', nargs='+', choices=SIMILARITIES, default=list(SIMILARITIES))
    args = parser.parse_args()

    settings = load_settings(args.dataset, k=args.k)
    run_dirs = find_runs(args.run_root, args.dataset, args.seed, args.init_no, args.tag, args.teacher)
    if not run_dirs:
        raise SystemExit(f'no evaluated runs found for {args.dataset} seed {args.seed}')

    for run_dir in run_dirs:
        results = attribute_run(run_dir, settings, tuple(args.similarity), gpu=args.gpu,
                                overwrite=args.overwrite or args.recompute_shap, data_root=args.data_root,
                                recompute_shap=args.recompute_shap)
        for sim, result in results.items():
            for utype in ('au', 'eu'):
                s = result[utype]['stats']
                print(f"{Path(run_dir)} {sim} k={settings.k} {utype.upper()}: n={s['n_nodes']} "
                      f"top {s['top']:.4f} ± {s['top_se']:.4f}, random {s['random']:.4f} ± {s['random_se']:.4f}, "
                      f"delta {s['delta']:.4f}, t {s['t_stat']:.2f}, p {s['p_value']:.1e}, d_z {s['cohens_dz']:.2f}")


if __name__ == '__main__':
    main()
