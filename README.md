# GraphUAT: Uncertainty Attribution in Graph Neural Networks

This is the official repository for the NeurIPS 2026 paper: [GraphUAT: Uncertainty Attribution in Graph Neural Networks](https://neurips.cc/virtual/2026/loc/sydney/poster/149147)

<p align="left">
  <a href="poster.png"><img src="poster.png" alt="GraphUAT poster" width="800"></a>
</p>

## Installation

Requires Linux x86-64 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest   # optional
```

## Data

PyTorch Geometric and OGB download the datasets into `data/` on first use: CoraML, CiteSeer, PubMed, AmazonPhotos, AmazonComputers, CoauthorCS, CoauthorPhysics and ogbn-arxiv.

TAGCora (Text-Attributed Cora) needs to be built from the raw text-attributed dataset in `raw_data/CoraRaw.pt`:

```bash
uv run scripts/prepare_tagcora.py
```

## Distillation

The following command trains the teacher, distills the student, and evaluates their alignment:

```bash
uv run scripts/run_distillation.sh CoraML --seed 123 --init-no 1 --gpu 0
```

For a step by step execution, use:

```bash
uv run scripts/train_teacher.py      --dataset CoraML --init-no 1 --gpu 0
uv run scripts/train_student.py      --dataset CoraML --init-no 1 --gpu 0
uv run scripts/evaluate_alignment.py --dataset CoraML --init-no 1
```

Every script runs on the CPU unless you pass `--gpu <index>`. `--omega` and `--lambda-reg` set the loss weights, and
`--set student.training.lr=0.005` changes any other setting.

Each run is a directory, `runs/<dataset>/<teacher>/seed<S>_init<I>/`, that holds its configuration, the teacher's predictions, both checkpoints and `metrics.json`. Load one with:

```python
from graphuat.runs import load_run

data, teacher, student, config = load_run('runs/CoraML/GCN/seed123_init1')
prediction = student(data)
prediction.network_aleatoric_uncertainty, prediction.network_epistemic_uncertainty
```

Default settings are in `configs/`.

## Attribution

Both stages run on every trained run of a dataset (pass `--init-no` to pick some):

```bash
uv run scripts/attribute_features.py --dataset CoraML --gpu 0
uv run scripts/attribute_network.py  --dataset CoraML --gpu 0 -k 5 10 20 50
```

- Results go to `<run>/attribution/`.
- `--recompute-shap` and `--recompute-scores` redo the cached first stage.
- Settings are in `configs/attribution.yaml`.

## Bayesian GCN teacher

To use a Bayesian teacher, as in Sec. 4.4 of the paper, pass `--teacher BayesianGCN` to every script:

```bash
uv run scripts/run_distillation.sh CoraML --teacher BayesianGCN --init-no 1 --gpu 0
uv run scripts/attribute_features.py --dataset CoraML --teacher BayesianGCN --gpu 0
uv run scripts/attribute_network.py  --dataset CoraML --teacher BayesianGCN --gpu 0
```

Its settings are in `configs/teacher_bgcn.yaml`.

## Repository layout

```
gpn/        Graph Posterior Network (fork of Stadler et al., 2021): data, layers, models, training
graphuat/   run management, alignment metrics, feature and network attribution
configs/    teacher, student and per-dataset settings
scripts/    command-line entry points
tests/      unit tests
```

## Licence

This project is licensed under the MIT License, see `LICENSE` file for details. 

## Cite

Please cite our paper if you use GraphUAT or this code in your work:
```latex
@inproceedings{
    armgaan2026graphuat,
    title={GraphUAT: Uncertainty Attribution in Graph Neural Networks},
    author={Burouj Armgaan and Karan Raj Singh and Abhirup Mondal and Sayan Ranu},
    booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
    year={2026},
    url={https://openreview.net/forum?id=sV9yc7CpY9}
}
```