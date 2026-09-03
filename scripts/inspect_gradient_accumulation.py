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
LEARNING_RATE = 1e-4
GRADIENT_ACCUMULATION_STEPS = 4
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


# --------------------------
# Model components
# --------------------------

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


# Freeze the pretrained model weights.
text_encoder.requires_grad_(False)
vae.requires_grad_(False)
unet.requires_grad_(False)


# Add trainable LoRA adapters.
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


# The frozen components aren't training.
text_encoder.eval()
vae.eval()

# The UNet contains our trainable LoRA adapters.
unet.train()

# Match our intended memory-saving configuration.
unet.enable_gradient_checkpointing()


text_encoder.to(device)
vae.to(device)
unet.to(device)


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
    weight_decay=0.01,
)

optimizer.zero_grad()

torch.manual_seed(SEED)


# --------------------------
# Accumulate four samples
# --------------------------

for micro_step, batch in enumerate(dataloader):
    pixel_values = batch["pixel_values"].to(device)
    captions = batch["caption"]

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
    # Caption → embeddings
    # --------------------------

    text_inputs = tokenizer(
        list(captions),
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
    # Random noise + timestep
    # --------------------------

    noise = torch.randn(
        latents.shape,
        dtype=latents.dtype,
        device=device,
    )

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
    # Predict noise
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

    # We're accumulating four gradients before one
    # optimizer update, so average each contribution.
    scaled_loss = (
        loss
        / GRADIENT_ACCUMULATION_STEPS
    )

    scaled_loss.backward()

    print(
        f"micro-step {micro_step + 1}: "
        f"timestep={timesteps.item():3d} "
        f"loss={loss.item():.6f}"
    )

    # --------------------------
    # Optimizer update
    # --------------------------

    if (
        (micro_step + 1)
        % GRADIENT_ACCUMULATION_STEPS
        == 0
    ):
        optimizer.step()
        optimizer.zero_grad()

        print(
            ">>> optimizer.step() "
            f"after {micro_step + 1} samples"
        )

        break