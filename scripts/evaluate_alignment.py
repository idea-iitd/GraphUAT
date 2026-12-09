#!/usr/bin/env python3
"""Compute student-teacher alignment (Table 1b) for an existing run."""
import argparse
import json

from graphuat.cli import add_common_arguments
from graphuat.runs import build_config, evaluate_run, run_directory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()

    config = build_config(args.dataset, args.seed, args.init_no, args.data_root, teacher=args.teacher)
    run_dir = run_directory(args.run_root, config, args.tag)
    print(json.dumps(evaluate_run(run_dir, data_root=args.data_root), indent=2))


if __name__ == '__main__':
    main()
