# Stable Diffusion / LoRA Experiments

## Reusable experiment runner

For new training experiments, use the manifest runner:

```bash
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --dry-run
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --stage analyze
```

The full command trains and generates validation images; analysis alone reads existing artifacts. Existing runs require explicit `--overwrite` before replacing training outputs. See [the experiment guide](../experiments/README.md) for copying manifests, all stage commands, output paths, and supported settings.

The scripts below remain learning artifacts. `train_lora.py` retains its original standalone behavior, including automatic validation; the new `src/core/` trainer separates these stages.


This project builds toward training a LoRA on a custom art dataset. The scripts are intentionally small inspection experiments: each isolates one part of the Stable Diffusion training pipeline so it can be understood before everything is combined into a full trainer.

The rough progression is:

```text
Images
  ↓
Metadata / captions
  ↓
Dataset validation
  ↓
Stable Diffusion 1.5 architecture
  ↓
LoRA architecture + rank
  ↓
Image buckets / crops
  ↓
VAE latents
  ↓
Diffusion noise
  ↓
UNet prediction
  ↓
Loss + gradients + optimizer
  ↓
DataLoader / batching
  ↓
Gradient accumulation
  ↓
Full LoRA training
```

---

## Dataset Preparation

### Generate metadata

```bash
uv run python scripts/bootstrap_metadata.py
```

Creates the initial JSONL metadata used to associate training images with their captions.

Current project metadata:

```text
data/metadata.pop-art-v1.jsonl
```

Training images live under:

```text
data/training/pop-art-v1/images/
```

**Concepts**

* Training examples
* Image/caption pairs
* Captions vs. trigger words
* JSONL dataset metadata
* Keeping raw artwork separate from processed training data

**Variables/data to pay attention to**

* metadata file path
* image filename/path
* caption/text for each image
* trigger token, if one is included in the caption
* one JSON object per training image

The important relationship is essentially:

```text
image → caption → training example
```

---

### Validate the dataset

```bash
uv run python scripts/validate_dataset.py
```

Checks that the dataset is internally consistent before GPU/ML work begins.

This is the "fail cheaply" step: malformed metadata or a missing image is much easier to discover here than halfway through training.

**Concepts**

* Dataset integrity
* Image dimensions
* Image modes such as RGB/RGBA
* Missing files
* Invalid metadata
* Caption validation

**Variables/data to pay attention to**

* image path
* image width
* image height
* image mode
* caption
* total image count
* validation errors/warnings

---

# Model Architecture

## Inspect Stable Diffusion 1.5

```bash
uv run python scripts/inspect_sd15.py
```

Loads Stable Diffusion 1.5 and exposes the major components that normally get hidden behind a pipeline call.

The important mental model is:

```text
prompt
  ↓
tokenizer
  ↓
text encoder
  ↓
text embeddings
                 ┌───────────────┐
image → VAE → latent → UNet → predicted noise
                 ↑
             scheduler
```

**Concepts**

* Stable Diffusion pipeline
* Tokenizer
* CLIP text encoder
* VAE
* UNet
* Scheduler
* Model parameters

**Variables/objects to pay attention to**

```python
tokenizer
text_encoder
vae
unet
scheduler
```

You may also see some or all of these hanging off a pipeline:

```python
pipe.unet
pipe.vae
pipe.text_encoder
pipe.tokenizer
pipe.scheduler
```

The important distinction is that **Stable Diffusion is not one neural network**. It is several components cooperating.

For LoRA training, the `unet` becomes particularly important because that is where most of the LoRA adapters we care about are inserted.

---

# LoRA Architecture

## Inspect LoRA

```bash
uv run python scripts/inspect_lora.py
```

Shows what changes when LoRA adapters are attached to the base model.

Instead of retraining Stable Diffusion's enormous weight matrices directly, LoRA adds two much smaller trainable matrices that approximate an update to the original weights.

Conceptually:

```text
Original Stable Diffusion weight
        W
        │
        │ remains frozen
        ↓
   original output
        +
   LoRA adjustment
     A × B
```

**Concepts**

* Frozen parameters
* Trainable parameters
* Low-rank matrices
* LoRA adapters
* Attention layers
* Parameter-efficient fine-tuning

**Variables to pay attention to**

```python
r
lora_alpha
target_modules
```

And when inspecting parameters:

```python
param.requires_grad
```

The key distinction is:

```text
base model parameters → frozen

LoRA parameters → trainable
```

The optimizer therefore updates only a tiny fraction of the complete Stable Diffusion model.

---

## Compare LoRA rank

```bash
uv run python scripts/compare_lora_rank.py
```

Compares LoRA configurations using different **rank (`r`)** values.

Rank controls the size of the low-rank representation LoRA is allowed to learn.

For example:

```text
r = 4
r = 8
r = 16
r = 32
```

Higher rank generally means:

```text
more trainable parameters
        ↓
more representational capacity
        ↓
larger LoRA / more memory / more computation
```

It does **not** automatically mean a better model.

**Concepts**

* Matrix rank
* Model capacity
* Parameter count
* Training cost
* LoRA file size
* Underfitting vs. unnecessary capacity

**Variables to pay attention to**

```python
r
lora_alpha
trainable_params
total_params
```

Also watch the shapes of the LoRA matrices themselves.

This experiment connects the abstract idea of "rank" to something concrete: **changing `r` changes how many numbers the optimizer is allowed to modify.**

---

# Image Preparation

## Inspect resolution buckets

```bash
uv run python scripts/inspect_buckets.py
```

Explores how differently shaped artwork can be grouped into resolution buckets.

Your source artwork does not all have the same aspect ratio. Forcing every image directly into something like `512 × 512` would distort many images.

Instead:

```text
portrait images  → portrait bucket
square images    → square bucket
landscape images → landscape bucket
```

**Concepts**

* Aspect ratio
* Resolution
* Bucketing
* Batching
* Preserving composition
* Minimizing crop/stretch distortion

**Variables/data to pay attention to**

```text
width
height
aspect_ratio
bucket_width
bucket_height
```

The fundamental calculation is:

```text
aspect_ratio = width / height
```

The bucket selection then attempts to find an appropriate training resolution for that shape.

---

## Inspect bucket cropping

```bash
uv run python scripts/inspect_bucket_crop.py
```

Takes the bucket decision one step further and examines what actually happens to an image when it is resized/cropped to fit its chosen bucket.

**Concepts**

* Resize
* Scale
* Crop
* Aspect-ratio preservation
* Training resolution
* Information loss at image boundaries

**Variables/data to pay attention to**

```text
original_width
original_height
target_width
target_height
scale
crop coordinates
```

Think of the distinction this way:

```text
inspect_buckets.py
    ↓
Where should this image go?

inspect_bucket_crop.py
    ↓
What happens to the actual pixels once it gets there?
```

This matters particularly for your artwork because composition, borders, collage elements, patterns, and edge details can be important stylistic information.

---

# Latent Diffusion

## Inspect VAE latents

```bash
uv run python scripts/inspect_latent.py
```

Shows the transition from an ordinary image into the compressed representation Stable Diffusion actually operates on.

Stable Diffusion does not normally diffuse the full RGB image.

Instead:

```text
RGB image
   ↓
  VAE
   ↓
latent representation
```

For SD 1.5, a `512 × 512` image is represented spatially as a much smaller latent, typically resembling:

```text
image:   [3, 512, 512]

latent:  [4, 64, 64]
```

The exact leading dimensions depend on batching.

**Concepts**

* VAE
* Encoder
* Latent space
* Tensor shape
* Compression
* Latent scaling

**Variables to pay attention to**

```python
pixel_values
latents
vae
```

And commonly:

```python
vae.config.scaling_factor
```

The big conceptual shift here is:

> From this point forward, training is mostly manipulating **latents**, not image pixels.

---

# Diffusion

## Inspect diffusion noise

```bash
uv run python scripts/inspect_diffusion_noise.py
```

Takes a clean latent and adds a controlled amount of random noise according to a diffusion timestep.

The core operation is conceptually:

```python
noisy_latents = scheduler.add_noise(
    latents,
    noise,
    timesteps,
)
```

**Concepts**

* Gaussian/random noise
* Diffusion timestep
* Noise schedule
* Clean latent
* Noisy latent
* Forward diffusion process

**Variables to pay attention to**

```python
latents
noise
timesteps
noisy_latents
scheduler
```

The relationship is:

```text
latents
   +
random noise
   +
timestep
   ↓
scheduler.add_noise(...)
   ↓
noisy_latents
```

The timestep is important because the UNet needs to know **how noisy the sample currently is**, not merely receive the noisy tensor.

---

## Visualize diffusion noise

```bash
uv run python scripts/visualize_diffusion_noise.py
```

Visualizes the idea explored numerically by `inspect_diffusion_noise.py`.

Rather than only looking at tensor shapes and values, this makes it possible to see what progressively noisier versions of an image/latent represent.

**Concepts**

* Diffusion progression
* Noise levels
* Timesteps
* Visual intuition for the scheduler

**Variables to compare**

```python
timesteps
noise
noisy_latents
```

Pay particular attention to how changing the timestep changes the amount of useful information remaining in the sample.

---

# UNet Prediction

## Inspect the UNet prediction

```bash
uv run python scripts/inspect_unet_prediction.py
```

Feeds a noisy latent through the UNet.

This gets very close to the central operation used during Stable Diffusion training:

```text
noisy latent
      +
 timestep
      +
text embeddings
      ↓
     UNet
      ↓
predicted noise
```

The model knows:

```text
"What does the noisy image currently look like?"
"What timestep am I at?"
"What did the caption say?"
```

It tries to predict the noise that was added.

**Concepts**

* UNet forward pass
* Conditioning
* Text embeddings
* Timestep embeddings
* Noise prediction
* Training target

**Variables to pay attention to**

```python
noisy_latents
timesteps
encoder_hidden_states
noise
noise_pred
```

You may also see the UNet result exposed through something like:

```python
unet_output.sample
```

For the normal SD 1.5 epsilon-prediction case:

```text
actual noise     = target
UNet prediction  = prediction
```

Those two values give us what we need to calculate the training loss.

---

# Training

## Inspect one LoRA training step

```bash
uv run python scripts/inspect_lora_training_step.py
```

Combines the previous experiments into the first recognizable machine-learning training step.

Conceptually:

```text
image
 ↓
VAE
 ↓
latents
 ↓
add random noise
 ↓
noisy_latents
 ↓
UNet + LoRA
 ↓
predicted noise
 ↓
compare with actual noise
 ↓
loss
 ↓
loss.backward()
 ↓
gradients
 ↓
optimizer.step()
 ↓
LoRA weights change
```

**Concepts**

* Forward pass
* Target
* Prediction
* Loss
* Backpropagation
* Gradient
* Optimizer
* Learning rate
* Frozen base model
* Trainable LoRA parameters

**Variables/methods to pay attention to**

```python
noise
noise_pred
loss

loss.backward()

optimizer
optimizer.step()
optimizer.zero_grad()
```

Also inspect:

```python
parameter.grad
parameter.requires_grad
```

This script ties directly back to the optimizer experiments from earlier lessons.

Remember:

```text
gradient ≠ amount the parameter changed
```

A gradient is a **rate/sensitivity** telling the optimizer how the loss responds to movement in that parameter.

For the earlier concrete example:

```text
x changed by: 0.01
y changed by: 0.0601

gradient ≈ 0.0601 / 0.01
gradient ≈ 6.01
```

The optimizer then combines gradients with things like the learning rate to decide how parameters should actually move.

---

# Feeding the Trainer

## Inspect the DataLoader

```bash
uv run python scripts/inspect_dataloader.py
```

Moves from processing a single handcrafted example to feeding training examples systematically.

The DataLoader is the bridge between:

```text
dataset on disk
```

and:

```text
training loop
```

Instead of manually loading one image:

```text
dataset
   ↓
DataLoader
   ↓
batch
   ↓
training step
```

**Concepts**

* Dataset
* DataLoader
* Batch
* Batch size
* Shuffle
* Iteration
* Collation
* Epoch

**Variables to pay attention to**

```python
dataset
dataloader
batch
batch_size
shuffle
```

And inside a batch, expect values representing things such as:

```text
pixel_values
captions / input_ids
```

The key conceptual distinction is:

```text
Dataset     = knows how to retrieve one training example

DataLoader  = knows how to efficiently feed groups of examples
```

---

# Effective Batch Size

## Inspect gradient accumulation

```bash
uv run python scripts/inspect_gradient_accumulation.py
```

Shows how gradients from several smaller batches can be accumulated before changing the LoRA weights.

Without accumulation:

```text
batch
 ↓
backward()
 ↓
optimizer.step()
 ↓
zero_grad()
```

With accumulation:

```text
batch 1 → backward() ┐
batch 2 → backward() ├─ accumulated gradients
batch 3 → backward() │
batch 4 → backward() ┘
                     ↓
              optimizer.step()
                     ↓
              optimizer.zero_grad()
```

This is particularly useful when GPU memory limits the batch size you can process at once.

**Concepts**

* Gradient accumulation
* Micro-batch
* Effective batch size
* Optimizer step
* GPU memory
* Loss scaling

**Variables to pay attention to**

```python
batch_size
gradient_accumulation_steps
step
loss
```

And particularly the timing of:

```python
loss.backward()
optimizer.step()
optimizer.zero_grad()
```

A useful relationship is:

```text
effective batch size
    =
batch size
    ×
gradient accumulation steps
```

For example:

```text
batch_size:                  2
gradient_accumulation_steps: 4

effective batch size:        8
```

The important thing to observe is that `backward()` can happen several times before `optimizer.step()`.

`optimizer.step()` is the moment the trainable LoRA parameters actually change.

---

# Recommended Lesson Order

When revisiting the experiments, run them in this order:

```bash
# 1. Build the dataset
uv run python scripts/bootstrap_metadata.py
uv run python scripts/validate_dataset.py

# 2. Understand the base model
uv run python scripts/inspect_sd15.py

# 3. Understand what LoRA changes
uv run python scripts/inspect_lora.py
uv run python scripts/compare_lora_rank.py

# 4. Understand image preprocessing
uv run python scripts/inspect_buckets.py
uv run python scripts/inspect_bucket_crop.py

# 5. Move from pixels into Stable Diffusion's latent space
uv run python scripts/inspect_latent.py

# 6. Understand diffusion
uv run python scripts/inspect_diffusion_noise.py
uv run python scripts/visualize_diffusion_noise.py

# 7. Make the denoiser perform a prediction
uv run python scripts/inspect_unet_prediction.py

# 8. Perform an actual LoRA training step
uv run python scripts/inspect_lora_training_step.py

# 9. Feed real batches into training
uv run python scripts/inspect_dataloader.py

# 10. Accumulate gradients across batches
uv run python scripts/inspect_gradient_accumulation.py
```

At this point, nearly all of the important pieces required by a real LoRA training loop have been inspected independently.

The remaining jump is primarily **composition**: putting these pieces into a repeatable multi-epoch training loop, saving the trained LoRA weights, and then testing the resulting adapter during inference.
