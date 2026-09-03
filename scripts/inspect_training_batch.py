import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    UNet2DConditionModel,
)
from peft import LoraConfig
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
)

from jh_model.dataset import ArtDataset


MODEL_ID = "runwayml/stable-diffusion-v1-5"

LORA_RANK = 4
SEED = 1337


device = torch.device("mps")


# --------------------------
# Dataset + DataLoader
# --------------------------

dataset = ArtDataset()

generator = torch.Generator()
generator.manual_seed(SEED)

dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0,
    generator=generator,
)

batch = next(iter(dataloader))

pixel_values = batch["pixel_values"].to(device)
caption = batch["caption"]


print("--- batch ---")
print("file:", batch["file_name"][0])
print("caption:", caption[0])
print(
    "pixels:",
    tuple(pixel_values.shape),
)


# --------------------------
# Model components
# --------------------------

print("\nLoading model components...")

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


text_encoder.requires_grad_(False)
vae.requires_grad_(False)
unet.requires_grad_(False)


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

text_encoder.to(device)
vae.to(device)
unet.to(device)


# --------------------------
# Image → latent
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
# Caption → conditioning
# --------------------------

text_inputs = tokenizer(
    list(caption),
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
# Noise + random timestep
# --------------------------

torch.manual_seed(SEED)

noise = torch.randn(
    latents.shape,
    dtype=latents.dtype,
).to(device)

timesteps = torch.randint(
    0,
    noise_scheduler.config.num_train_timesteps,
    (latents.shape[0],),
    device=device,
    dtype=torch.long,
)

noisy_latents = noise_scheduler.add_noise(
    latents,
    noise,
    timesteps,
)


# --------------------------
# UNet prediction + loss
# --------------------------

predicted_noise = unet(
    noisy_latents,
    timesteps,
    encoder_hidden_states=text_embeddings,
).sample

loss = F.mse_loss(
    predicted_noise.float(),
    noise.float(),
)


print("\n--- training inputs ---")
print(
    "latent:",
    tuple(latents.shape),
)
print(
    "text embeddings:",
    tuple(text_embeddings.shape),
)
print(
    "random timestep:",
    timesteps.item(),
)
print(
    "noise:",
    tuple(noise.shape),
)

print("\n--- prediction ---")
print(
    "predicted noise:",
    tuple(predicted_noise.shape),
)
print(
    "loss:",
    loss.item(),
)