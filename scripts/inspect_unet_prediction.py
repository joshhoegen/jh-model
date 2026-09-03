from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor

from diffusers import StableDiffusionPipeline


MODEL_ID = "runwayml/stable-diffusion-v1-5"

IMAGE_PATH = Path(
    "data/training/pop-art-v1/images/IMG_1546.jpg"
)

PROMPT = "a black cat surrounded by hearts"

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

print("Loading Stable Diffusion pipeline...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
)

pipe.vae.requires_grad_(False)
pipe.text_encoder.requires_grad_(False)
pipe.unet.requires_grad_(False)

pipe.vae.to(device)
pipe.text_encoder.to(device)
pipe.unet.to(device)

with Image.open(IMAGE_PATH) as image:
    image = image.convert("RGB")
    print("source size:", image.size)

    bucket = choose_bucket(image.size)
    print("bucket:", bucket)

    image = resize_and_center_crop(image, bucket)
    print("processed size:", image.size)

pixel_values = pil_to_tensor(image).float()
pixel_values = pixel_values / 255.0
pixel_values = pixel_values * 2.0 - 1.0
pixel_values = pixel_values.unsqueeze(0).to(device)

with torch.no_grad():
    latents = pipe.vae.encode(
        pixel_values
    ).latent_dist.sample()

    latents = latents * pipe.vae.config.scaling_factor

print("\n--- latent ---")
print("shape:", tuple(latents.shape))
print("dtype:", latents.dtype)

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

noisy_latents = pipe.scheduler.add_noise(
    latents,
    noise,
    timestep,
)

text_inputs = pipe.tokenizer(
    [PROMPT],
    padding="max_length",
    max_length=pipe.tokenizer.model_max_length,
    truncation=True,
    return_tensors="pt",
)

input_ids = text_inputs.input_ids.to(device)

with torch.no_grad():
    text_embeddings = pipe.text_encoder(
        input_ids
    )[0]

print("\n--- text conditioning ---")
print("prompt:", PROMPT)
print("input_ids shape:", tuple(input_ids.shape))
print("text_embeddings shape:", tuple(text_embeddings.shape))

with torch.no_grad():
    predicted_noise = pipe.unet(
        noisy_latents,
        timestep,
        encoder_hidden_states=text_embeddings,
    ).sample

print("\n--- UNet prediction ---")
print("timestep:", timestep.item())
print("actual noise shape:", tuple(noise.shape))
print("predicted noise shape:", tuple(predicted_noise.shape))

mse = F.mse_loss(predicted_noise, noise)
mae = (predicted_noise - noise).abs().mean()

print("MSE loss vs actual noise:", mse.item())
print("average absolute difference:", mae.item())