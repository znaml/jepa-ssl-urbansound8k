# jepa-ssl-urbansound8k

**Code Archive:** [![DOI](https://zenodo.org/badge/github/1519220028.svg)](https://doi.org/10.5281/zenodo.25828876)
**Thesis PDF (56 pages):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.THESIS_ID.svg)](https://doi.org/10.5281/zenodo.10.5281/zenodo.25828877)

# JEPA-SSL for Label-Efficient Environmental Sound Classification

Predictive latent self-distillation (JEPA-style self-supervised learning) for
environmental sound classification on [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html).

> **Thesis:** *Predictive Latent Self-Distillation for Label-Efficient Environmental Sound Classification on UrbanSound8K*
> (MSc Data Science, Savitribai Phule Pune University)

## Overview

A CNN backbone (ParallelBlock + DWRes stages, 240 output channels) is paired with a
hybrid attention encoder. An online encoder sees a masked sequence of spectrogram
tokens and predicts the embedding produced by an EMA target encoder. Training
starts either from a supervised backbone or from random initialisation.

The learned representations are evaluated with:

- **Linear probe (LP)**: frozen encoder, linear classifier only.
- **Full fine-tune (FT)**: end-to-end training, optionally initialised from the LP head (LP-FT).
- **Representation maturation**: LP F1 at each saved SSL checkpoint.

## Key findings

- Supervised baseline (ParallelAttenNet, 4-channel features): **test macro F1 0.8930**, val macro F1 0.8704.
- Linear-probe F1 peaks early in SSL training and degrades under aggressive masking for pretrained backbones.
- Pretrained initialisation is necessary for JEPA refinement at this dataset scale.

Full tables will be generated into [`results/tables.md`](results/tables.md) (see [Results](#results)).

## Repository structure

```
jepa-ssl-urbansound8k/
├── configs/                      # YAML experiment configs (layered via _base_)
│   ├── base.yaml                 # all defaults
│   ├── exp1_pretrained_mask065.yaml
│   ├── ablA_pretrained_mask035.yaml
│   ├── ablB_random_mask035.yaml
│   ├── ablA_pretrained_mask035_lpft.yaml
│   ├── ablB_random_mask035_lpft.yaml
│   ├── ablC_maturation_pre65.yaml / _pre35.yaml / _rand35.yaml
│   └── supervised_baseline.yaml
├── src/jepa_ssl/                 # installable Python package
│   ├── config.py                 # config loading, overrides, validation
│   ├── utils/                    # seeding, device/VRAM helpers, console + JSON logging
│   ├── data/                     # metadata splits, audio, features, cache, datasets, loaders
│   ├── models/                   # CNN blocks, backbone, attention, JEPA, heads
│   ├── training/                 # SSL pretraining, linear probe, fine-tune, shared loops
│   ├── experiments/              # checkpoint handling, stage pipeline, maturation curve
│   └── reporting/                # results aggregation into markdown tables
├── scripts/
│   ├── train_supervised.py       # CLI: supervised baseline (starting point for SSL)
│   ├── run_experiment.py         # CLI: run stages for one config
│   ├── verify_reproduction.py    # CLI: re-evaluate saved checkpoints vs the thesis tables
│   └── make_tables.py            # CLI: build results/tables.md from runs/
├── tests/                        # pytest suite (config, features, model shapes, losses)
├── results/
│   ├── supervised_baseline.json  # reference numbers for the supervised anchor
│   ├── thesis_reference.json     # thesis Tables 4.1 and 4.3 as data (used by the verifier)
│   └── tables.md                 # will generate after all runs are complete
├── checkpoints/                  # supervised_backbone.pth goes here (git-ignored)
├── data/                         # UrbanSound8K goes here (git-ignored)
├── cache/                        # feature cache (git-ignored, auto-built)
├── runs/                         # per-experiment outputs (git-ignored)
├── docs/REPRODUCIBILITY.md       # what can / cannot be reproduced, and why
├── .github/workflows/ci.yml      # lint + tests on push
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Getting started

### Requirements

- Python 3.10+
- NVIDIA GPU recommended. The thesis runs used a Quadro P2000 (5 GB) with batch size 20.
  CPU works but is slow.

### Installation

```bash
git clone https://github.com/<your-username>/jepa-ssl-urbansound8k.git
cd jepa-ssl-urbansound8k
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Install the PyTorch build that matches your CUDA version first if the default wheel is wrong for your machine
(see https://pytorch.org/get-started/locally/).

### Data

Download UrbanSound8K and extract it to `data/UrbanSound8K/` so the layout is:

```
data/UrbanSound8K/
├── audio/fold1/ ... fold10/
└── metadata/UrbanSound8K.csv
```

Splits follow the official 10-fold protocol: folds 1–8 train, fold 9 validation, fold 10 test.
The loader checks that these sets do not overlap.

### Supervised backbone checkpoint

The SSL experiments start from the supervised baseline. Train it using:

```bash
python scripts/train_supervised.py          # writes runs/supervised_baseline/supervised_baseline_best.pth
cp runs/supervised_baseline/supervised_baseline_best.pth checkpoints/supervised_backbone.pth
```

The baseline keeps the thesis settings: cuDNN disabled, no AMP, epoch-dependent SpecAugment, RoomSimulator augmentation (needs `pyroomacoustics`), and the `interpolate` contrast resize.

## Quick start

Run the full pipeline (cache, SSL pretraining, linear probe, fine-tune) for the main experiment:

```bash
python scripts/run_experiment.py --config configs/exp1_pretrained_mask065.yaml --stages all
```

Smoke test with 1 epoch per stage, to check the environment before a full run:

```bash
python scripts/run_experiment.py --config configs/exp1_pretrained_mask065.yaml \
    --stages all --runs-root /tmp/smoke \
    --set ssl.epochs=1 --set probe.epochs=1 --set finetune.epochs=1
```

Run the rest of the experiment matrix and build the tables:

```bash
python scripts/run_experiment.py --config configs/ablA_pretrained_mask035.yaml --stages all
python scripts/run_experiment.py --config configs/ablB_random_mask035.yaml --stages all
for c in pre65 pre35 rand35; do
  python scripts/run_experiment.py --config configs/ablC_maturation_$c.yaml --stages maturation
done
python scripts/make_tables.py --runs-root runs --out results/tables.md
```

## Experiment matrix

| Config | Backbone init | Mask ratio | SSL checkpoints from | Linear probe | Fine-tune starts from |
|---|---|---|---|---|---|
| `exp1_pretrained_mask065` | pretrained | 0.65 | own run | yes | LP head (LP-FT) |
| `ablA_pretrained_mask035` | pretrained | 0.35 | own run | yes | random head |
| `ablB_random_mask035` | random | 0.35 | own run | yes | random head |
| `ablA_pretrained_mask035_lpft` | pretrained | 0.35 | `ablA_pretrained_mask035` | yes | LP head (LP-FT) |
| `ablB_random_mask035_lpft` | random | 0.35 | `ablB_random_mask035` | yes | LP head (LP-FT) |
| `ablC_maturation_pre65` | pretrained | 0.65 | `exp1_pretrained_mask065` ep005–ep040 | 10-epoch LP at each checkpoint | n/a |
| `ablC_maturation_pre35` | pretrained | 0.35 | `ablA_pretrained_mask035` ep005–ep040 | 10-epoch LP at each checkpoint | n/a |
| `ablC_maturation_rand35` | random | 0.35 | `ablB_random_mask035` ep005–ep040 | 10-epoch LP at each checkpoint | n/a |

The two `_lpft` variants reuse the SSL checkpoints of their parent run and differ only in
whether fine-tuning is initialised from the linear-probe head.

## Command-line reference

`scripts/run_experiment.py`

| Flag | Default | Description |
|---|---|---|
| `--config PATH` | required | Experiment YAML. `_base_` inheritance is resolved automatically. |
| `--stages {all,cache,ssl,probe,finetune,maturation} ...` | `all` | Stages to run, in order. `all` = cache, ssl, probe, finetune. |
| `--set KEY=VALUE` | none | Dot-notation override, repeatable. Values are parsed as YAML. |
| `--data-root PATH` | `data.root` in config | Location of the UrbanSound8K folder. |
| `--runs-root PATH` | `runs` | Parent directory for run outputs. |
| `--device {auto,cuda,cpu}` | `auto` | Compute device. |
| `--seed INT` | config value | Shortcut for `--set run.seed=INT`. |
| `--force` | off | Retrain SSL even if the final checkpoint already exists. |

`scripts/make_tables.py`

| Flag | Default | Description |
|---|---|---|
| `--runs-root PATH` | `runs` | Directory containing run folders. |
| `--baseline PATH` | `results/supervised_baseline.json` | Supervised anchor numbers. |
| `--out PATH` | `results/tables.md` | Markdown output file. |

## Configuration

Configs are layered. Each experiment file inherits from `configs/base.yaml` with `_base_` and overrides only what differs:

```yaml
# configs/ablA_pretrained_mask035.yaml
_base_: base.yaml
run:
  name: ablA_pretrained_mask035
model:
  init: pretrained
  mask_ratio: 0.35
finetune:
  lp_init: false
```

Main sections in `base.yaml`:

| Section | Purpose |
|---|---|
| `run` | Name, seed, deterministic flag |
| `data` | Paths, audio/feature parameters, batch size, folds |
| `model` | Init (`pretrained` or `random`), checkpoint path, mask ratio |
| `ssl` | SSL epochs, LR and cosine schedule, EMA τ schedule, grad clip, `reuse_run` |
| `probe` | LP epochs, LR, warmup, `freeze_encoder_bn` |
| `finetune` | FT epochs, LR, head LR multiplier, label smoothing, mixup, augmentation flags, `lp_init` |
| `maturation` | Source run and checkpoint epochs |

Invalid configs fail fast. The loader rejects unknown `model.init` values, mask ratios outside (0, 1), and overlapping train/val/test folds.

## Outputs

Each run writes to `runs/<run.name>/`:

```
runs/exp1_pretrained_mask065/
├── config_resolved.yaml     # exact config used (after _base_ and overrides)
├── metrics.json             # summary of every stage that ran
├── ckpts/ep001.pth … ep040.pth   # SSL checkpoints
├── ssl_log.json             # per-epoch loss, embedding variance, τ, LR
├── probe/                   # lp_best.pth, lp_log.json
└── finetune/                # ft_best.pth, ft_log.json
```

Maturation runs write `runs/<name>/maturation.csv` and one probe folder per checkpoint.

## Reproducibility

**Exact reproduction of a full re-training is not promised, and this repository does not claim it.** GPU kernel
selection, process-wide RNG sharing in the original scripts and library versions all affect the last digits (see
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)). What is provided instead:

1. **Artifact verification (exact).** `scripts/verify_reproduction.py` re-evaluates the saved thesis checkpoints on
   folds 9 and 10 and compares every value with thesis Tables 4.1 and 4.3. Identical weights on identical
   features must reproduce the reported numbers to four decimals; any difference is reported as `MISMATCH`.
2. **Downstream re-runs (within seed noise).** Starting from the saved SSL checkpoints, `--stages probe finetune`
   reproduces the evaluation protocols. Expect agreement within seed variance, not identity.
3. **Self-consistency.** Every stage re-seeds at its start, so a stage's result does not depend on which stages ran
   before it. Set `run.deterministic: true` for deterministic kernels (slower).
4. **Provenance.** Each run stores `config_resolved.yaml`, `environment.json` (library versions, CUDA/cuDNN, GPU) and
   `metrics.json`.

Known caveats, all documented with evidence in `docs/REPRODUCIBILITY.md`: the thesis text and the SSL code differ
in the contrast-channel resize (`data.contrast_resize`: `zoom` in the SSL scripts, `interpolate` in the baseline),
and in the noise-reduction mode. Single-seed results are reported; run several seeds before claiming differences
smaller than seed noise.


## Results

Supervised anchor (from `results/supervised_baseline.json`):

| Model | Val macro F1 | Test macro F1 |
|---|---|---|
| Supervised ParallelAttenNet (4-ch) | 0.8704 | 0.8930 |

Run the experiments and then:

```bash
python scripts/make_tables.py
```

This writes `results/tables.md` with the linear-probe, fine-tune and maturation tables.

## Testing

```bash
pytest -q
```

The tests cover config loading and validation, feature shapes and normalisation, backbone and JEPA output
shapes, and the cosine loss. They run on CPU and do not require the dataset.

## Migrating from the original scripts

- Run folder names match the original scripts (`exp1_pretrained_mask065`, `ablA_pretrained_mask035`,
  `ablB_random_mask035`), so existing `ep040.pth` checkpoints load without renaming. Move them into `runs/<name>/ckpts/`.
- Original feature caches (`_cache_features/`, `_cache_audio/`) are not reused (the new cache is keyed by feature parameters). The new cache uses a different layout and is rebuilt automatically.
- Hardcoded Windows paths are removed. Pass `--data-root` or set `data.root`.
- The original `main()` skipped SSL and loaded checkpoints directly. The equivalent here is `--stages probe finetune`, or
  `ssl` with its default skip-if-checkpoint-exists behaviour.

## Citation

If you use this code, please cite the thesis and the dataset:

```bibtex
@mastersthesis{zaid_ssl_urbansound8k,
  title  = {When Does Self-Supervised Learning Help? Predictive Latent Self-Distillation for
            Label-Efficient Environmental Sound Classification on UrbanSound8K},
  author = {Zaid},
  school = {Savitribai Phule Pune University},
  year   = {2026}
}

@inproceedings{salamon2014urbansound,
  title     = {A Dataset and Taxonomy for Urban Sound Research},
  author    = {Salamon, Justin and Jacoby, Christopher and Bello, Juan Pablo},
  booktitle = {Proceedings of the 22nd ACM International Conference on Multimedia},
  year      = {2014}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

- UrbanSound8K by Salamon, Jacoby and Bello.
- Thesis advisor: Dr. Manisha Bharati.
