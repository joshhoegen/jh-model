import torch

from diffusers import StableDiffusionPipeline
from peft import LoraConfig

MODEL_ID = "runwayml/stable-diffusion-v1-5"
RANKS = [2, 4, 8, 16, 32]


def count_trainable(model):
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


for rank in RANKS:
    print(f"\n--- rank {rank} ---")

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
    )

    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=[
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
        ],
    )

    pipe.unet.add_adapter(lora_config)

    trainable = count_trainable(pipe.unet)

    print("trainable parameters:", trainable)