"""Training extracted from scripts/train_lora.py; learning script retained."""
import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)

import gc

from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
)

from jh_model.dataset import ArtDataset


from .runtime import select_device, write_json

def count_trainable_parameters(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

def save_lora(unet, output_dir):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    lora_state_dict = (
        get_peft_model_state_dict(unet)
    )

    lora_state_dict = (
        convert_state_dict_to_diffusers(
            lora_state_dict
        )
    )

    StableDiffusionPipeline.save_lora_weights(
        save_directory=output_dir,
        unet_lora_layers=lora_state_dict,
        # Preserve alpha/rank scaling when loading an experiment with alpha != rank.
        unet_lora_adapter_metadata=unet.peft_config["default"].to_dict(),
        safe_serialization=True,
    )


def train(context):
    config = context.config
    model_id = config["model"]["base_model"]
    data_config = config["data"]
    lora_config = config["lora"]
    training_config = config["training"]
    epochs = training_config["epochs"]
    output_dir = context.output
    rank = lora_config["rank"]
    alpha = lora_config["alpha"]

    batch_size = training_config["batch_size"]
    gradient_accumulation_steps = (
        training_config[
            "gradient_accumulation_steps"
        ]
    )

    learning_rate = training_config["learning_rate"]
    weight_decay = training_config["weight_decay"]
    seed = training_config["seed"]

    gradient_checkpointing = training_config.get(
        "gradient_checkpointing",
        False,
    )

    device = select_device(config["runtime"]["device"])

    torch.manual_seed(seed)

    print("--- training config ---")
    print("device:", device)
    print("epochs:", epochs)
    print("batch size:", batch_size)
    print(
        "gradient accumulation:",
        gradient_accumulation_steps,
    )
    print("learning rate:", learning_rate)
    print("LoRA rank:", rank)
    print("LoRA alpha:", alpha)
    print("output:", output_dir)

    # --------------------------
    # Dataset + DataLoader
    # --------------------------

    dataset = ArtDataset(
        metadata_file=data_config["metadata_file"],
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )

    updates_per_epoch = math.ceil(
        len(dataloader)
        / gradient_accumulation_steps
    )

    print("\n--- dataset ---")
    print("samples:", len(dataset))
    print("batches per epoch:", len(dataloader))
    print(
        "optimizer updates per epoch:",
        updates_per_epoch,
    )

    # --------------------------
    # Model components
    # --------------------------

    print("\nLoading model components...")

    tokenizer = CLIPTokenizer.from_pretrained(
        model_id,
        subfolder="tokenizer",
    )

    text_encoder = CLIPTextModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
    )

    vae = AutoencoderKL.from_pretrained(
        model_id,
        subfolder="vae",
    )

    unet = UNet2DConditionModel.from_pretrained(
        model_id,
        subfolder="unet",
    )

    noise_scheduler = DDPMScheduler.from_pretrained(
        model_id,
        subfolder="scheduler",
    )

    if noise_scheduler.config.prediction_type != "epsilon":
        raise ValueError("This trainer currently supports epsilon prediction models only")

    # Freeze pretrained weights.
    text_encoder.requires_grad_(False)
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    # Add trainable LoRA weights.
    unet_lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights="gaussian",
        target_modules=[
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
        ],
    )

    unet.add_adapter(unet_lora_config)

    text_encoder.eval()
    vae.eval()
    unet.train()

    if gradient_checkpointing:
        unet.enable_gradient_checkpointing()

    text_encoder.to(device)
    vae.to(device)
    unet.to(device)

    trainable_parameters = [
        parameter
        for parameter in unet.parameters()
        if parameter.requires_grad
    ]

    print(
        "trainable LoRA parameters:",
        count_trainable_parameters(unet),
    )

    # --------------------------
    # Optimizer
    # --------------------------

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    optimizer.zero_grad()

    # --------------------------
    # Training
    # --------------------------

    global_update = 0
    total_samples = epochs * len(dataloader)
    max_steps = training_config["max_steps"]
    checkpoint_every = training_config["checkpoint_every"]
    loss_records = []

    print("\n--- training ---")

    for epoch in range(epochs):
        epoch_loss = 0.0

        for micro_step, batch in enumerate(dataloader):
            pixel_values = batch[
                "pixel_values"
            ].to(device)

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
                max_length=(
                    tokenizer.model_max_length
                ),
                truncation=True,
                return_tensors="pt",
            )

            with torch.no_grad():
                text_embeddings = text_encoder(
                    text_inputs.input_ids.to(device)
                )[0]

            # --------------------------
            # Diffusion noise
            # --------------------------

            noise = torch.randn(
                latents.shape,
                dtype=latents.dtype,
                device=device,
            )

            timesteps = torch.randint(
                0,
                (
                    noise_scheduler.config
                    .num_train_timesteps
                ),
                (latents.shape[0],),
                device=device,
                dtype=torch.long,
            )

            noisy_latents = (
                noise_scheduler.add_noise(
                    latents,
                    noise,
                    timesteps,
                )
            )

            # --------------------------
            # Predict noise
            # --------------------------

            predicted_noise = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=(
                    text_embeddings
                ),
            ).sample

            loss = F.mse_loss(
                predicted_noise.float(),
                noise.float(),
            )

            epoch_loss += loss.item()

            # --------------------------
            # Gradient accumulation
            # --------------------------

            group_start = (
                micro_step
                // gradient_accumulation_steps
            ) * gradient_accumulation_steps

            group_size = min(
                gradient_accumulation_steps,
                len(dataloader) - group_start,
            )

            scaled_loss = loss / group_size

            scaled_loss.backward()

            is_accumulation_boundary = (
                (micro_step + 1)
                % gradient_accumulation_steps
                == 0
            )

            is_last_batch = (
                micro_step + 1
                == len(dataloader)
            )

            if (
                is_accumulation_boundary
                or is_last_batch
            ):
                optimizer.step()
                optimizer.zero_grad()

                global_update += 1
                loss_records.append({"update": global_update, "epoch": epoch + 1,
                                     "microbatch_loss": loss.item()})
                write_json(context.logs / "loss.json", loss_records)
                if global_update % checkpoint_every == 0:
                    save_lora(unet, context.checkpoints / f"step-{global_update:06d}")

                samples_seen = (
                    epoch * len(dataloader)
                    + micro_step
                    + 1
                )

                print(
                    f"epoch {epoch + 1}/{epochs} | "
                    f"update "
                    f"{global_update}/"
                    f"{max_steps} | "
                    f"samples "
                    f"{samples_seen}/{total_samples} | "
                    f"loss={loss.item():.6f}"
                )

                if global_update >= max_steps:
                    break

        print(f">>> epoch {epoch + 1} | mean processed batch loss={epoch_loss / (micro_step + 1):.6f}")
        if global_update >= max_steps:
            break

    # --------------------------
    # Save LoRA only
    # --------------------------

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------
    # Save final LoRA
    # --------------------------

    print("\nSaving final LoRA weights...")

    save_lora(
        unet,
        context.final,
    )

    print(
        "final LoRA saved:",
        context.final,
    )


    # --------------------------
    # Release training memory
    # --------------------------

    del optimizer
    del trainable_parameters
    del noise_scheduler
    del unet
    del vae
    del text_encoder
    del tokenizer

    gc.collect()

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


