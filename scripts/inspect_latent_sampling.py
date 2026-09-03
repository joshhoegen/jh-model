from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from diffusers import AutoencoderKL


MODEL_ID = "runwayml/stable-diffusion-v1-5"

IMAGE_PATH = Path(
    "data/training/pop-art-v1/images/IMG_1546.jpg"
)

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


device = torch.device("mps")

with Image.open(IMAGE_PATH) as image:
    image = image.convert("RGB")

    print("source size:", image.size)

    bucket = choose_bucket(image.size)
    print("bucket:", bucket)

    image = resize_and_center_crop(image, bucket)

    print("processed size:", image.size)

# PIL gives us ordinary 0–255 image values.
pixel_values = pil_to_tensor(image).float()

# Convert 0–255 → 0–1.
pixel_values = pixel_values / 255.0

# Stable Diffusion's VAE expects approximately -1 → 1.
pixel_values = pixel_values * 2.0 - 1.0

# Add the batch dimension.
pixel_values = pixel_values.unsqueeze(0)

print("\n--- pixel tensor ---")
print("shape:", tuple(pixel_values.shape))
print("dtype:", pixel_values.dtype)
print("min:", pixel_values.min().item())
print("max:", pixel_values.max().item())

print("\nLoading VAE...")

vae = AutoencoderKL.from_pretrained(
    MODEL_ID,
    subfolder="vae",
    torch_dtype=torch.float32,
)

vae.requires_grad_(False)
vae.to(device)

pixel_values = pixel_values.to(device)

with torch.no_grad():
    latent_distribution = vae.encode(
        pixel_values
    ).latent_dist

    latent_mean = latent_distribution.mean

    sample_a = latent_distribution.sample()
    sample_b = latent_distribution.sample()

print("\n--- latent distribution ---")
print("mean shape:", tuple(latent_mean.shape))

print(
    "sample A vs mean average difference:",
    (sample_a - latent_mean).abs().mean().item(),
)

print(
    "sample B vs mean average difference:",
    (sample_b - latent_mean).abs().mean().item(),
)

print(
    "sample A vs sample B average difference:",
    (sample_a - sample_b).abs().mean().item(),
)