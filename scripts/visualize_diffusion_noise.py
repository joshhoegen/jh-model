from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from diffusers import AutoencoderKL, DDPMScheduler


MODEL_ID = "runwayml/stable-diffusion-v1-5"

IMAGE_PATH = Path(
    "data/training/pop-art-v1/images/IMG_1546.jpg"
)

OUTPUT_DIR = Path(
    "outputs/diffusion-noise"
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


def decode_latents(vae, latents):
    # Undo SD 1.5's latent scaling before VAE decoding.
    latents = latents / vae.config.scaling_factor

    with torch.no_grad():
        decoded = vae.decode(latents).sample

    # VAE output is approximately -1 → 1.
    decoded = decoded / 2 + 0.5
    decoded = decoded.clamp(0, 1)

    # [1, 3, H, W] → [H, W, 3]
    decoded = (
        decoded[0]
        .permute(1, 2, 0)
        .cpu()
        .float()
        .numpy()
    )

    decoded = (decoded * 255).round().astype("uint8")

    return Image.fromarray(decoded)


device = torch.device("mps")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
pixel_values = pixel_values.unsqueeze(0)
pixel_values = pixel_values.to(device)


print("Loading VAE...")

vae = AutoencoderKL.from_pretrained(
    MODEL_ID,
    subfolder="vae",
    torch_dtype=torch.float32,
)

vae.requires_grad_(False)
vae.to(device)


with torch.no_grad():
    latents = (
        vae.encode(pixel_values)
        .latent_dist
        .sample()
    )

    latents = (
        latents
        * vae.config.scaling_factor
    )


noise_scheduler = DDPMScheduler.from_pretrained(
    MODEL_ID,
    subfolder="scheduler",
)

torch.manual_seed(1337)

noise = torch.randn(
    latents.shape,
    dtype=latents.dtype,
).to(device)


# Save the VAE reconstruction without diffusion noise.
clean_image = decode_latents(
    vae,
    latents,
)

clean_path = OUTPUT_DIR / "timestep-clean.jpg"
clean_image.save(clean_path)

print("saved:", clean_path)


for timestep_value in [50, 500, 900]:
    timestep = torch.tensor(
        [timestep_value],
        device=device,
        dtype=torch.long,
    )

    noisy_latents = noise_scheduler.add_noise(
        latents,
        noise,
        timestep,
    )

    decoded = decode_latents(
        vae,
        noisy_latents,
    )

    output_path = (
        OUTPUT_DIR
        / f"timestep-{timestep_value}.jpg"
    )

    decoded.save(output_path)

    print("saved:", output_path)