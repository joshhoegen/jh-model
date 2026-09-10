# AGENTS.md

## Project

This repository is a learning and experimentation project for training Stable Diffusion LoRAs on the owner's artwork.

The project has two simultaneous goals:

1. Produce useful LoRA models and a repeatable experiment workflow.
2. Preserve enough visibility into the ML pipeline that the owner can learn the underlying concepts rather than treating training as a black box.

The owner is an experienced JavaScript/Python software engineer and artist. Prefer software-engineering intuition and concrete tensor/value examples before introducing unnecessary mathematical formalism.

## Current state

The first end-to-end LoRA training run and its initial diagnostics are complete.

Most existing exploratory and educational work currently lives in:

```text
scripts/
```

Do not aggressively migrate or rewrite those scripts simply to make the repository look more organized. They are useful learning artifacts.

As behavior becomes reusable across experiments, move or extract that behavior into:

```text
src/core/
```

The current architectural goal is a manifest-driven experiment ecosystem covering:

```text
train
validate
analyze
```

where `analyze` can include:

```text
checkpoint image comparison
LoRA-weight comparison
experiment summary
experiment-specific add-ons
```

## Repository boundaries

### Reusable core code

Use:

```text
src/core/
```

for behavior that should work across experiments.

Expected examples include:

- manifest/config loading
- experiment context and path resolution
- training primitives
- checkpoint discovery
- deterministic validation
- generic checkpoint comparison
- generic LoRA-weight analysis
- experiment summaries
- extension/add-on registration

Core modules must not depend on hard-coded experiment names.

### Experiment-specific code

Use:

```text
src/experiments/<experiment-name>/
```

when an experiment requires behavior that cannot reasonably be expressed through configuration.

Examples:

- custom analysis algorithms
- special validation logic
- experiment-specific callbacks
- new diagnostics being evaluated before promotion to core

Do not create experiment-specific Python code for ordinary parameter variation.

### Commit-worthy experiment data

Use:

```text
experiments/
```

for information that should be retained in Git.

Examples:

- manifests
- validation prompt definitions
- small summaries
- experiment hypotheses/notes
- small configuration snapshots

### Generated artifacts

Use:

```text
outputs/<experiment-name>/
```

for generated or heavyweight artifacts that are not useful to commit.

Expected structure:

```text
outputs/<experiment-name>/
├── checkpoints/
├── final/
├── validation/
├── analysis/
├── diagnostics/
└── logs/
```

`outputs/` should remain gitignored.

Do not write generated artifacts directly into repository-level directories when an experiment output directory is available.

### Dataset

Canonical metadata:

```text
data/metadata.pop-art-v1.jsonl
```

Current prepared training images:

```text
data/training/pop-art-v1/images/
```

Raw artwork:

```text
data/raw/pop-art/
```

`data/raw/` and `data/training/` are intentionally gitignored.

The metadata JSONL is intended to be committed.

## Manifest-first design

Ordinary experiment variation belongs in manifests.

Examples:

- base-model identifier
- dataset paths
- output paths
- LoRA rank
- LoRA alpha
- learning rate
- batch size
- gradient accumulation
- max steps / epochs
- checkpoint frequency
- validation prompts
- validation seeds
- inference steps
- guidance scale
- enabled analysis modules

If a request can be expressed by changing a value, prefer changing the manifest rather than adding branching logic to Python.

Code changes are appropriate when introducing a genuinely new behavior or analysis.

## Experiment orchestration

The intended high-level flow is:

```text
manifest
   ↓
train
   ↓
validate
   ↓
analyze
```

Training is the expensive, state-changing stage.

Validation is also compute-heavy and should use deterministic prompts/seeds/settings so checkpoints can be compared fairly.

Analysis should operate on existing artifacts and be safe to rerun without retraining.

Keep individual operations modular even when one top-level runner orchestrates them.

A runner should eventually support full experiments and individual stages, for example:

```bash
uv run python scripts/run_experiment.py experiments/<experiment>.yaml
uv run python scripts/run_experiment.py experiments/<experiment>.yaml --stage train
uv run python scripts/run_experiment.py experiments/<experiment>.yaml --stage validate
uv run python scripts/run_experiment.py experiments/<experiment>.yaml --stage analyze
```

Do not build a generic DAG/workflow framework unless a real project requirement emerges. Simple Python orchestration is preferred.

## Experiment context

Centralize resolved paths and experiment identity rather than reconstructing paths throughout the codebase.

Prefer an object or equivalent abstraction that can expose concepts such as:

```text
experiment name
manifest path
experiment output directory
checkpoint directory
final model path
validation directory
analysis directory
diagnostics directory
log directory
```

Path conventions should be defined once.

## Add-ons and extension points

Experiments should be able to enable optional behavior without replacing core functions.

Prefer explicit extension points or a small registry over arbitrary monkey-patching or complicated dependency injection.

An add-on should receive the resolved experiment/config context plus its own configuration.

New behavior can begin under:

```text
src/experiments/<experiment-name>/
```

If it becomes broadly useful, consider promoting it into `src/core/`.

## Existing scripts

Most current implementation and learning work is still under `scripts/`.

Important scripts include:

```text
scripts/bootstrap_metadata.py
scripts/validate_dataset.py
scripts/inspect_sd15.py
scripts/inspect_lora.py
scripts/compare_lora_rank.py
scripts/inspect_buckets.py
scripts/inspect_bucket_crop.py
scripts/inspect_latent.py
scripts/inspect_diffusion_noise.py
scripts/visualize_diffusion_noise.py
scripts/inspect_unet_prediction.py
scripts/inspect_lora_training_step.py
scripts/inspect_dataloader.py
scripts/inspect_gradient_accumulation.py
```

Before implementing a new version of functionality, inspect these scripts for an existing implementation that can be reused or extracted.

Do not create a parallel trainer or diagnostic implementation without first checking the existing code.

## Python environment

Use the project's `uv` environment.

Prefer commands in this form:

```bash
uv run python ...
```

Current project environment has used:

```text
Python         3.11
torch          2.13.0
diffusers      0.40.0
transformers   5.16.1
accelerate     1.14.0
peft           0.20.0
safetensors    0.8.0
```

Development is currently on Apple Silicon with MPS available.

Do not assume CUDA-only behavior.

Where device-specific behavior is needed, account for MPS.

## Development preferences

Preserve existing comments unless they are incorrect or obsolete.

Prefer standard Python and library-native solutions over unnecessary dependencies.

Avoid broad refactors while implementing a focused experiment feature.

Do not delete working code merely because a cleaner abstraction is being introduced. Confirm before removing substantial existing code or learning scripts.

Prefer small, inspectable changes.

When introducing an abstraction, keep the original behavior easy to trace.

## Learning-oriented code

For educational/diagnostic scripts, visible intermediate values are intentional.

Useful output includes:

- tensor shapes
- current parameter values
- gradients
- loss values
- optimizer state
- checkpoint identifiers
- input/output paths

Do not remove these merely because they would be noisy in production code.

When explaining gradient behavior, treat the gradient as a rate/sensitivity rather than the raw change in output. A useful existing intuition anchor is:

```text
x changed by: 0.01
y changed by: 0.0601

gradient ≈ 0.0601 / 0.01 = 6.01
```

Use variable/value anchors like these when mathematical explanation is needed.

## Safety around expensive operations

Training and checkpoint validation can be expensive.

Before changing code in a way that would automatically retrain or regenerate large validation sets, make that behavior explicit.

Analysis should normally be rerunnable against existing artifacts.

Do not couple report/plot changes to training.

## Git and generated files

Do not commit:

```text
data/raw/
data/training/
outputs/
model checkpoints
generated validation images
large intermediate tensors/artifacts
secrets or Hugging Face tokens
```

Do commit, when useful:

```text
source code
manifests
metadata JSONL
small experiment descriptions
small summaries
documentation
```

## Immediate direction

The next major development task is to create the first reusable experiment orchestration using the existing training and diagnostic code as the source implementation.

The intended approach is:

```text
1. inspect existing scripts
2. define manifest/config structure
3. define experiment context/output contract
4. adapt existing training behavior to core primitives
5. add deterministic validation
6. add analysis
7. add a thin orchestration runner
8. create a first experiment that exercises the full path
```

Keep this implementation deliberately small. The project is still discovering which experiment abstractions are genuinely useful.

## Caveats
Do not read large files without asking to avoid token usage
