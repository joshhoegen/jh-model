from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"

PROMPT = "jhpop, a robot in love"
# "jhpop, a black cat surrounded by hearts"
SEED = 1337

OUTPUT_DIR = Path(
    "outputs/pop-art-v1/checkpoint-comparison-robot"
    # "outputs/pop-art-v1/checkpoint-comparison"
)

CHECKPOINTS = [
    ("epoch-01", Path("outputs/pop-art-v1/checkpoints/epoch-01")),
    ("epoch-04", Path("outputs/pop-art-v1/checkpoints/epoch-04")),
    ("epoch-07", Path("outputs/pop-art-v1/checkpoints/epoch-07")),
    ("epoch-10", Path("outputs/pop-art-v1/checkpoints/epoch-10")),
]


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

image.save(
    OUTPUT_DIR / "base.png"
)


# --------------------------
# LoRA checkpoints
# --------------------------

for name, checkpoint_dir in CHECKPOINTS:
    print(f"Generating {name}...")

    pipe.load_lora_weights(
        checkpoint_dir,
        weight_name="pytorch_lora_weights.safetensors",
        adapter_name="jhpop",
    )

    for lora_weight in [0.5, 1.0, 1.5, 2.0]:
        pipe.set_adapters(
            "jhpop",
            adapter_weights=lora_weight,
        )

        image = generate_image()

        image.save(
            OUTPUT_DIR
            / f"weight-{lora_weight:.1f}.png"
        )

    # Return to the untouched base model before
    # loading the next checkpoint.
    pipe.unload_lora_weights()


print("\nSaved comparison to:")
print(OUTPUT_DIR)