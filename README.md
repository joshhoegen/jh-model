# jh-model

A hands-on Stable Diffusion / LoRA learning project focused on training image models on my own artwork while building a practical understanding of the underlying ML concepts.

The project is intentionally both **educational** and **experimental**. The goal is not only to produce a useful LoRA, but also to understand what is happening during preprocessing, diffusion, training, checkpointing, validation, and weight updates.

## Current status

The first end-to-end LoRA training run and its initial diagnostics are complete.

The first reusable manifest pipeline is implemented and verified on MPS:

- TOML configuration and experiment-scoped outputs
- separate training, validation, and analysis stages
- deterministic prompt/seed comparisons
- checkpoint image sheets and LoRA tensor statistics
- run logs, configuration snapshots, and experiment summaries

Start with [the experiment guide](experiments/README.md). Optional custom behavior can be added explicitly as needs emerge; there is no dynamic add-on loader yet.

Most of the current learning and diagnostic work still lives under [`scripts/`](./scripts). As reusable behavior stabilizes, it will gradually move into [`src/core/`](./src/core).

## Project layout

```text
jh-model/
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
│
├── data/
│   ├── metadata.pop-art-v1.jsonl
│   ├── raw/
│   │   └── pop-art/
│   └── training/
│       └── pop-art-v1/
│           └── images/
│
├── experiments/
│   └── ...
│
├── outputs/
│   └── ...
│
├── scripts/
│   └── ...
│
└── src/
    ├── core/
    ├── experiments/
    │   └── <experiment-name>/
    └── jh_model/
```

### `scripts/`

This is where most of the current work lives.

The scripts were built while learning the Stable Diffusion and LoRA training pipeline piece by piece. Many intentionally expose intermediate tensors, optimizer state, latent shapes, scheduler behavior, and other values that would normally be hidden inside a higher-level training framework.

Over time, reusable functionality should move into `src/core/`, while the scripts can remain useful as focused learning tools and diagnostic entry points.

### `src/core/`

Reusable experiment functionality belongs here.

The goal is for this package to eventually own generic behavior such as:

```text
manifest loading
experiment context / paths
training
checkpoint discovery
validation generation
checkpoint comparison
LoRA-weight analysis
experiment summaries
```

Core code should not know about a specific experiment such as `pop-art-v1`. Experiment-specific variation should come from manifests or explicit extensions.

### `src/experiments/<experiment-name>/`

Experiment-specific code belongs here when configuration alone is not enough.

Examples:

- a new diagnostic algorithm
- a custom validation strategy
- a special comparison method
- an experiment-only callback or add-on

Ordinary parameter changes such as LoRA rank, learning rate, checkpoint cadence, prompts, seeds, or paths should stay in the experiment manifest rather than requiring Python changes.

### `experiments/`

This directory contains experiment information worth committing to Git.

Examples include:

- experiment manifests
- validation prompt definitions
- small summaries
- configuration snapshots
- notes describing the hypothesis or purpose of a run

Large model artifacts and generated images do not belong here.

### `outputs/`

Generated and reproducible experiment artifacts live here and should normally remain out of Git.

Each experiment should write beneath its own directory:

```text
outputs/<experiment-name>/
├── checkpoints/
├── final/
├── validation/
├── analysis/
├── diagnostics/
└── logs/
```

This keeps heavyweight or transient files separate from the experiment definitions that we want to preserve in the repository.

### `data/`

Current dataset layout:

```text
data/
├── metadata.pop-art-v1.jsonl
├── raw/
│   └── pop-art/
└── training/
    └── pop-art-v1/
        └── images/
```

The canonical caption metadata file is:

```text
data/metadata.pop-art-v1.jsonl
```

Raw and prepared training images are intentionally gitignored. Metadata is intended to be committed.

## Environment

The project currently uses:

- Python 3.11
- `uv`
- PyTorch with Apple Metal / MPS
- Diffusers
- Transformers
- Accelerate
- PEFT
- Safetensors

Recent working versions include:

```text
torch          2.13.0
diffusers      0.40.0
transformers   5.16.1
accelerate     1.14.0
peft           0.20.0
safetensors    0.8.0
```

On the current Apple Silicon development machine:

```python
torch.backends.mps.is_available() == True
```

## Setup

Install project dependencies with `uv`:

```bash
uv sync
```

Run Python tools through the project environment:

```bash
uv run python <script>
```

Hugging Face credentials should be provided through a project-local, gitignored environment mechanism rather than committed to the repository.

## Dataset workflow

### Generate metadata

```bash
uv run python scripts/bootstrap_metadata.py
```

Creates or bootstraps the JSONL metadata used to pair training images with captions.

### Validate the dataset

```bash
uv run python scripts/validate_dataset.py
```

Checks the prepared training dataset before starting an expensive training run.

## Learning and diagnostic scripts

### Model and LoRA inspection

```bash
uv run python scripts/inspect_sd15.py
uv run python scripts/inspect_lora.py
uv run python scripts/compare_lora_rank.py
```

These inspect the base Stable Diffusion model, LoRA modules, and how LoRA rank changes the number and shape of trainable parameters.

### Bucketing and crops

```bash
uv run python scripts/inspect_buckets.py
uv run python scripts/inspect_bucket_crop.py
```

These explore how differently sized source artwork is grouped, resized, and cropped for training.

### Latents and diffusion noise

```bash
uv run python scripts/inspect_latent.py
uv run python scripts/inspect_diffusion_noise.py
uv run python scripts/visualize_diffusion_noise.py
```

These make the VAE latent representation and diffusion/noise process visible rather than treating them as black boxes.

### UNet prediction

```bash
uv run python scripts/inspect_unet_prediction.py
```

Examines the denoiser input/output path and how the UNet predicts the noise component used by the training objective.

### LoRA training step

```bash
uv run python scripts/inspect_lora_training_step.py
```

Walks through a focused LoRA training step so parameter gradients and optimizer updates can be inspected directly.

### Data loading

```bash
uv run python scripts/inspect_dataloader.py
```

Shows how images, captions, tokenized text, and training tensors move through the data-loading path.

### Gradient accumulation

```bash
uv run python scripts/inspect_gradient_accumulation.py
```

Explores how gradients are accumulated over multiple batches before `optimizer.step()` is applied.

## Experiment architecture

The intended experiment lifecycle is:

```text
manifest
   │
   ▼
train
   │
   ▼
validate checkpoints
   │
   ▼
analyze
   ├── compare generated checkpoint outputs
   ├── compare LoRA weights
   └── summarize the experiment
```

Training and validation are kept distinct from analysis because they are the compute-heavy operations. Analysis should be rerunnable without retraining or regenerating images.

The manifest runner is implemented. Start with the bounded pipeline smoke experiment:

```bash
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --dry-run
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml
```

The full run performs four optimizer updates, generates six validation images, and creates comparison reports. It uses real compute. Output goes to `outputs/pop-art-pipeline-smoke/`; existing output is protected unless you explicitly pass `--overwrite`.

Run a single stage with `--stage train`, `--stage validate`, or `--stage analyze`. Analysis uses saved artifacts and does not regenerate images. See [the experiment guide](experiments/README.md) for manifest fields, stage prerequisites, outputs, limitations, and how to copy an experiment.

Reusable implementation lives in `src/core/`; the CLI is `scripts/run_experiment.py`. Original learning scripts remain intact. TOML follows the existing trainer and needs no new config dependency.

## Experiment design principles

Configuration should handle ordinary variations:

```text
dataset paths
base model
LoRA rank / alpha
learning rate
batch size
gradient accumulation
number of training steps
checkpoint cadence
validation prompts
seeds
guidance scale
inference steps
enabled analyses
output locations
```

Code should change when an experiment introduces fundamentally new behavior.

The intended pattern is:

```text
new idea
   ↓
implement it once as reusable core behavior or an experiment add-on
   ↓
future experiments enable/configure it through a manifest
```

This keeps experimentation flexible without turning every run into its own training script.

## Learning philosophy

This project deliberately favors visible, inspectable steps over hiding everything behind a training framework.

The aim is to understand concepts such as:

- parameters and trainable weights
- loss
- gradients
- optimizers
- learning rate
- gradient accumulation
- LoRA rank and alpha
- latent representations
- diffusion noise
- schedulers
- UNet noise prediction
- checkpoint behavior

Where practical, scripts print current values and tensor shapes so changes can be connected back to the code that caused them.

The project will become more abstract as the fundamentals become familiar, but the low-level scripts are expected to remain useful for debugging and reference.
