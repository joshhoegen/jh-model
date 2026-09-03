from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
)
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig


MODEL_ID = "runwayml/stable-diffusion-v1-5"

IMAGE_PATH = Path(
    "data/training/pop-art-v1/images/IMG_1546.jpg"
)

CAPTION = "jhpop, a black cat surrounded by hearts"

LORA_RANK = 4
LEARNING_RATE = 1e-4

BUCKETS = [
    (512, 512),
    (448, 576),
    (384, 640),
    (576, 448),
    (640, 384),
]


def aspect_ratio(size):
    width, height = size
    return width / height


def choose_bucket(image_size):
    image_ratio = aspect_ratio(image_size)

    return min(
        BUCKETS,
        key=lambda bucket: abs(
            aspect_ratio(bucket) - image_ratio
        ),
    )


def resize_and_center_crop(image, target_size):
    target_width, target_height = target_size
    source_width, source_height = image.size

    scale = max(
        target_width / source_width,
        target_height / source_height,
    )

    resized_width = round(source_width * scale)
    resized_height = round(source_height * scale)

    image = image.resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )

    left = (resized_width - target_width) // 2
    top = (resized_height - target_height) // 2

    return image.crop(
        (
            left,
            top,
            left + target_width,
            top + target_height,
        )
    )


def count_trainable(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


device = torch.device("mps")

print("Loading model components...")

tokenizer = CLIPTokenizer.from_pretrained(
    MODEL_ID,
    subfolder="tokenizer",
)

text_encoder = CLIPTextModel.from_pretrained(
    MODEL_ID,
    subfolder="text_encoder",
)

vae = AutoencoderKL.from_pretrained(
    MODEL_ID,
    subfolder="vae",
)

unet = UNet2DConditionModel.from_pretrained(
    MODEL_ID,
    subfolder="unet",
)

noise_scheduler = DDPMScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler",
)


# Freeze all pretrained weights.
text_encoder.requires_grad_(False)
vae.requires_grad_(False)
unet.requires_grad_(False)


# Add the small trainable LoRA adapters.
lora_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_RANK,
    init_lora_weights="gaussian",
    target_modules=[
        "to_k",
        "to_q",
        "to_v",
        "to_out.0",
    ],
)

unet.add_adapter(lora_config)

print(
    "trainable LoRA parameters:",
    count_trainable(unet),
)


# Memory-saving technique we learned earlier.
unet.enable_gradient_checkpointing()


text_encoder.to(device)
vae.to(device)
unet.to(device)


# --------------------------
# Prepare one image
# --------------------------

with Image.open(IMAGE_PATH) as image:
    image = image.convert("RGB")
    bucket = choose_bucket(image.size)
    image = resize_and_center_crop(
        image,
        bucket,
    )

pixel_values = pil_to_tensor(image).float()
pixel_values = pixel_values / 255.0
pixel_values = pixel_values * 2.0 - 1.0
pixel_values = pixel_values.unsqueeze(0).to(device)


# --------------------------
# Encode image → latent
# --------------------------

with torch.no_grad():
    latents = vae.encode(
        pixel_values
    ).latent_dist.sample()

    latents = (
        latents
        * vae.config.scaling_factor
    )


# --------------------------
# Encode caption → embeddings
# --------------------------

text_inputs = tokenizer(
    [CAPTION],
    padding="max_length",
    max_length=tokenizer.model_max_length,
    truncation=True,
    return_tensors="pt",
)

with torch.no_grad():
    text_embeddings = text_encoder(
        text_inputs.input_ids.to(device)
    )[0]


# --------------------------
# Add known diffusion noise
# --------------------------

torch.manual_seed(1337)

noise = torch.randn(
    latents.shape,
    dtype=latents.dtype,
).to(device)

timestep = torch.tensor(
    [500],
    device=device,
    dtype=torch.long,
)

noisy_latents = noise_scheduler.add_noise(
    latents,
    noise,
    timestep,
)


# --------------------------
# Optimizer
# --------------------------

trainable_parameters = [
    parameter
    for parameter in unet.parameters()
    if parameter.requires_grad
]

optimizer = torch.optim.AdamW(
    trainable_parameters,
    lr=LEARNING_RATE,
    weight_decay=0.0,
)

optimizer.zero_grad()


# Grab LoRA parameter so we can watch it change.
watched_a_name = None
watched_a = None

watched_b_name = None
watched_b = None

for name, parameter in unet.named_parameters():
    if "lora_A" in name and watched_a is None:
        watched_a_name = name
        watched_a = parameter

    if "lora_B" in name and watched_b is None:
        watched_b_name = name
        watched_b = parameter

    if watched_a is not None and watched_b is not None:
        break


a_before = watched_a.detach().clone()
b_before = watched_b.detach().clone()

# --------------------------
# Second training step
# --------------------------

optimizer.zero_grad()

a_before_step_2 = watched_a.detach().clone()
b_before_step_2 = watched_b.detach().clone()


predicted_noise = unet(
    noisy_latents,
    timestep,
    encoder_hidden_states=text_embeddings,
).sample

loss_step_2 = F.mse_loss(
    predicted_noise.float(),
    noise.float(),
)

print("\n--- step 2 before backward ---")
print("loss:", loss_step_2.item())
print("A gradient:", watched_a.grad)
print("B gradient:", watched_b.grad)


loss_step_2.backward()

print("\n--- step 2 after backward ---")

print(
    "A gradient mean:",
    watched_a.grad.abs().mean().item(),
)

print(
    "B gradient mean:",
    watched_b.grad.abs().mean().item(),
)


optimizer.step()

a_after_step_2 = watched_a.detach().clone()
b_after_step_2 = watched_b.detach().clone()

print("\n--- step 2 after optimizer.step() ---")

print(
    "A changed by, average:",
    (
        a_after_step_2
        - a_before_step_2
    ).abs().mean().item(),
)

print(
    "B changed by, average:",
    (
        b_after_step_2
        - b_before_step_2
    ).abs().mean().item(),
)


# --------------------------
# Forward pass
# --------------------------

predicted_noise = unet(
    noisy_latents,
    timestep,
    encoder_hidden_states=text_embeddings,
).sample

loss = F.mse_loss(
    predicted_noise.float(),
    noise.float(),
)

print("\n--- before backward ---")
print("loss:", loss.item())

print("A:", watched_a_name)
print("A gradient:", watched_a.grad)

print("B:", watched_b_name)
print("B gradient:", watched_b.grad)



# --------------------------
# Backward pass
# --------------------------

loss.backward()

print("\n--- after backward ---")

print(
    "A gradient mean:",
    watched_a.grad.abs().mean().item(),
)

print(
    "B gradient mean:",
    watched_b.grad.abs().mean().item(),
)


# --------------------------
# AdamW update
# --------------------------

optimizer.step()

a_after = watched_a.detach().clone()
b_after = watched_b.detach().clone()

print("\n--- after optimizer.step() ---")

print(
    "A changed by, average:",
    (a_after - a_before).abs().mean().item(),
)

print(
    "B changed by, average:",
    (b_after - b_before).abs().mean().item(),
)

