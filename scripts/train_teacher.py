#!/usr/bin/env python3
"""Train a teacher and start a run directory."""
import argparse

from graphuat.cli import add_common_arguments, collect_overrides
from graphuat.runs import build_config, run_directory, train_teacher


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()

    config = build_config(args.dataset, args.seed, args.init_no, args.data_root, collect_overrides(args), teacher=args.teacher)
    run_dir = run_directory(args.run_root, config, args.tag)
    results = train_teacher(config, run_dir, gpu=args.gpu, overwrite=args.overwrite)

    print(f"{run_dir}: teacher test accuracy {results['test_accuracy']:.4f}")


if __name__ == '__main__':
    main()
