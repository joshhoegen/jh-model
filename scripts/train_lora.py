import argparse
import math
import tomllib
from pathlib import Path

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
import re

from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from transformers import (
    CLIPTextModel,
    CLIPTokenizer,
)

from jh_model.dataset import ArtDataset


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/train.pop-art-v1.toml",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override epochs from the config.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override output directory from the config.",
    )

    return parser.parse_args()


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
        safe_serialization=True,
    )


def load_validation_prompts(path):
    with open(path, "r", encoding="utf-8") as file:
        return [
            line.strip()
            for line in file
            if line.strip()
        ]


def slugify(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")[:60]


def generate_validation_images(
    model_id,
    lora_dir,
    prompts,
    output_dir,
    seed,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading inference pipeline...")

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
    )

    pipe.to("mps")

    # Hugging Face recommends attention slicing
    # for memory-constrained Apple Silicon.
    pipe.enable_attention_slicing()

    def generate_set(name):
        directory = output_dir / name

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(f"\nGenerating {name} validation images...")

        for index, prompt in enumerate(
            prompts,
            start=1,
        ):
            # New generator each time means the seed
            # is reproducible rather than consumed by
            # previous generations.
            generator = torch.Generator(
                device="cpu"
            ).manual_seed(
                seed + index
            )

            image = pipe(
                prompt=prompt,
                width=512,
                height=512,
                num_inference_steps=30,
                guidance_scale=7.5,
                generator=generator,
            ).images[0]

            filename = (
                f"{index:02d}-"
                f"{slugify(prompt)}.png"
            )

            image.save(
                directory / filename
            )

            print(
                f"saved {name}:",
                filename,
            )

    # First produce a control using untouched SD 1.5.
    generate_set("base")

    # Then add our trained LoRA.
    pipe.load_lora_weights(
        lora_dir,
        weight_name=(
            "pytorch_lora_weights.safetensors"
        ),
    )

    generate_set("lora")

def main():
    args = parse_args()

    # --------------------------
    # Config
    # --------------------------

    with open(args.config, "rb") as file:
        config = tomllib.load(file)

    model_config = config["model"]
    data_config = config["data"]
    lora_config = config["lora"]
    training_config = config["training"]
    output_config = config["output"]

    model_id = model_config["base_model"]

    epochs = (
        args.epochs
        if args.epochs is not None
        else training_config["epochs"]
    )

    output_dir = Path(
        args.output_dir
        if args.output_dir is not None
        else output_config["dir"]
    )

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

    device = torch.device("mps")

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

                samples_seen = (
                    epoch * len(dataloader)
                    + micro_step
                    + 1
                )

                print(
                    f"epoch {epoch + 1}/{epochs} | "
                    f"update "
                    f"{global_update}/"
                    f"{updates_per_epoch * epochs} | "
                    f"samples "
                    f"{samples_seen}/{total_samples} | "
                    f"loss={loss.item():.6f}"
                )

        average_epoch_loss = (
            epoch_loss / len(dataloader)
        )

        print(
            f">>> epoch {epoch + 1} complete | "
            f"average loss="
            f"{average_epoch_loss:.6f}"
        )

        checkpoint_dir = (
            output_dir
            / "checkpoints"
            / f"epoch-{epoch + 1:02d}"
        )

        save_lora(
            unet,
            checkpoint_dir,
        )

        print(
            "checkpoint saved:",
            checkpoint_dir,
        )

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
        output_dir,
    )

    print(
        "final LoRA saved:",
        output_dir,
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


    # --------------------------
    # Validation generation
    # --------------------------

    validation_prompts = load_validation_prompts(
        data_config["validation_prompts"]
    )

    validation_dir = (
        output_dir / "validation"
    )

    generate_validation_images(
        model_id=model_id,
        lora_dir=output_dir,
        prompts=validation_prompts,
        output_dir=validation_dir,
        seed=seed,
    )

    print("\ntraining + validation complete")


if __name__ == "__main__":
    main()