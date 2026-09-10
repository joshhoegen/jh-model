# Running and reusing experiments

An experiment consists of a TOML manifest, prompts, and notes in `experiments/<name>/`.
Its generated files live in gitignored `outputs/<name>/`. Run commands from the repository root using `uv`.

## First run

Prepare the dataset using the root README first. The metadata's `file_name` entries resolve relative to the metadata file's directory. The model must be cached locally or downloadable from Hugging Face.

```bash
# Check input paths, settings, and workload without loading models or creating outputs.
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --dry-run

# Four optimizer updates, six validation images, then analysis.
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml
```

The full command executes `train → validate → analyze` and stops on failure. Training and validation use real compute; this is not a mock smoke test. Four optimizer updates use up to 16 microbatches with the supplied accumulation setting.

## Individual stages

```bash
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --stage train
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --stage validate
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --stage analyze
```

Training requires a fresh experiment output directory. Validation requires the requested saved weights. Analysis reads existing artifacts and never retrains or generates diffusion images. With the default analysis modules, validation must already have completed.

A repeat training/full run fails when outputs exist. Prefer a new experiment name to preserve comparisons. `--overwrite` explicitly deletes **all outputs for that experiment** before training. On `--stage validate`, it replaces existing validation and removes stale analysis; run analysis afterward. Analysis can be rerun directly. There is no optimizer resume support.

Individual validation/analysis runs require the original resolved manifest and unchanged prompt contents. This prevents relabeling old artifacts with new parameters. Changing experiments means making a new manifest/name.

## Create the next experiment

1. Copy `experiments/pop-art-pipeline-smoke/` to `experiments/<new-name>/`.
2. Set `experiment.name` to that directory name.
3. Update `validation.prompts` to the new prompt file's repository-relative path.
4. Change rank, alpha, learning rate, update budget, checkpoint cadence, or prompts in TOML.
5. Update `validation.states` to checkpoints that the new run will actually save, then run `--dry-run`.
6. Record the hypothesis and later selected findings in the experiment README.

All manifest input paths resolve from the repository root; CLI manifest paths resolve from the current working directory. Output paths derive only from `experiment.name`. Do not put checkpoints or generated images in `experiments/`.

## Manifest fields

| Section | Fields and meaning |
| --- | --- |
| `experiment` | `name`: lowercase letters/digits with hyphens or underscores; matches parent directory |
| `model` | `base_model`: Stable Diffusion model identifier/path compatible with the existing SD 1.5 trainer |
| `data` | `metadata_file`: JSONL with `file_name` and `text`; image paths are metadata-relative |
| `runtime` | `device`: `auto`, `mps`, `cuda`, or `cpu`; auto prefers CUDA, then MPS, then CPU |
| `lora` | `rank`, `alpha`: positive integers; uses existing attention projection targets |
| `training` | `max_steps`: optimizer updates; `epochs`: upper epoch budget, checked to reach max_steps |
| `training` | `checkpoint_every`: optimizer update cadence; `batch_size`: currently 1 |
| `training` | `gradient_accumulation_steps`, `learning_rate`, `weight_decay`, `seed`, `gradient_checkpointing` |
| `training` | `mixed_precision`: currently only `"no"` (float32); old script's fp16 setting was not implemented |
| `validation` | `prompts`: one nonempty prompt per line, `#` comments allowed; `seeds`: distinct integers |
| `validation` | `states`: `base`, `final`, or explicit `step-000002`-style checkpoint names |
| `validation` | `inference_steps`, `guidance_scale`, `width`, `height` (dimensions divisible by 8) |
| `analysis` | `modules`: any of `images`, `weights`, `summary` |

The existing dataset selects aspect-ratio buckets. Batch size 1 avoids stacking images of different sizes. Training currently supports epsilon-prediction models and float32. Seeds make comparisons repeatable on the same software/device; they do not guarantee identical pixels across hardware or library versions.

## Find results

```text
outputs/<name>/
├── checkpoints/step-000002/pytorch_lora_weights.safetensors
├── final/pytorch_lora_weights.safetensors
├── validation/
│   ├── <state>/prompt-01-seed-1337.png
│   └── index.json                 # Prompts, settings, image paths
├── analysis/
│   ├── comparison-prompt-01-seed-1337.png
│   ├── weights.json
│   ├── summary.json
│   └── summary.md
├── diagnostics/
└── logs/
    ├── manifest.toml
    ├── resolved-config.json
    ├── prompts.txt
    ├── environment.json
    ├── loss.json
    └── <stage>.log / <stage>-status.json
```

Loss entries show the final microbatch loss at each update, not an averaged validation loss. Weight comparisons report raw saved adapter tensor norms and differences from the previous checkpoint; they do not score visual quality. Copy only selected small findings into Git; generated reports stay in outputs by default.

## Code changes and checks

Reusable behavior belongs in `src/core/`. Parameter variation needs no Python code. New experiment-specific algorithms can live in `src/experiments/<experiment_name>/`; use underscores for importable Python package names. The first version has a small explicit analysis registry in `core.analysis.MODULES`; there is no dynamic plugin loader. Add an explicit registration/config validation entry when introducing a new analyzer.

The original `scripts/train_lora.py` and educational scripts remain available. The new trainer was extracted from that script; use the manifest runner for new experiments.

```bash
uv run python -m unittest discover -s tests -v
```

These tests check configuration, stage ordering/isolation, failure handling, and overwrite protection without loading model weights. The actual smoke experiment verifies the ML path separately.
