from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"

PROMPT = "jhpop, a robot in love"
SEED = 1337

CHECKPOINT_DIR = Path(
    "outputs/pop-art-v1/checkpoints/epoch-10"
)

LORA_WEIGHTS = [
    0.5,
    1.0,
    1.5,
    2.0,
]

OUTPUT_DIR = Path(
    "outputs/pop-art-v1/lora-weight-comparison-robot"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

print("Loading Stable Diffusion...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
)

pipe.to("mps")
pipe.enable_attention_slicing()


def generate_image():
    # Recreate the generator every time so every image
    # starts from the exact same random noise.
    generator = torch.Generator(
        device="cpu"
    ).manual_seed(SEED)

    return pipe(
        prompt=PROMPT,
        width=512,
        height=512,
        num_inference_steps=30,
        guidance_scale=7.5,
        generator=generator,
    ).images[0]


# --------------------------
# Base model
# --------------------------

print("Generating base...")

image = generate_image()
image.save(OUTPUT_DIR / "base.png")


# --------------------------
# Load one LoRA checkpoint
# --------------------------

print("Loading LoRA checkpoint...")

pipe.load_lora_weights(
    CHECKPOINT_DIR,
    weight_name="pytorch_lora_weights.safetensors",
    adapter_name="jhpop",
)


# --------------------------
# Generate with different LoRA weights
# --------------------------

for lora_weight in LORA_WEIGHTS:
    print(f"Generating weight {lora_weight:.1f}...")

    pipe.set_adapters(
        "jhpop",
        adapter_weights=lora_weight,
    )

    image = generate_image()

    image.save(
        OUTPUT_DIR
        / f"weight-{lora_weight:.1f}.png"
    )


pipe.unload_lora_weights()

print("\nSaved comparison to:")
print(OUTPUT_DIR)