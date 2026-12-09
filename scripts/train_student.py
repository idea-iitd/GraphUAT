#!/usr/bin/env python3
"""Distill a student from the teacher of an existing run."""
import argparse

from graphuat.cli import add_common_arguments, collect_overrides
from graphuat.runs import build_config, run_directory, train_student


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    args = parser.parse_args()

    config = build_config(args.dataset, args.seed, args.init_no, args.data_root, teacher=args.teacher)
    run_dir = run_directory(args.run_root, config, args.tag)
    # teacher settings were fixed when the teacher was trained
    overrides = [o for o in collect_overrides(args) if o.startswith('student.')]
    results = train_student(run_dir, gpu=args.gpu, overrides=overrides, overwrite=args.overwrite)

    print(f"{run_dir}: student CE against the teacher on val nodes {results['val_CE_teacher']:.4f}")


if __name__ == '__main__':
    main()
