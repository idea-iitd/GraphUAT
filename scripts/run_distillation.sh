#!/usr/bin/env bash
# Teacher, student and alignment for one dataset. Run from anywhere:
#   uv run scripts/run_distillation.sh CoraML --seed 123 --init-no 1 --gpu 0
set -euo pipefail

cd "$(dirname "$0")/.."
dataset="$1"
shift

python scripts/train_teacher.py --dataset "${dataset}" "$@"
python scripts/train_student.py --dataset "${dataset}" "$@"
python scripts/evaluate_alignment.py --dataset "${dataset}" "$@"
