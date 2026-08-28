import torch

from diffusers import StableDiffusionPipeline
from peft import LoraConfig

MODEL_ID = "runwayml/stable-diffusion-v1-5"
LORA_RANK = 4


def count_parameters(model):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


print("Loading Stable Diffusion 1.5...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
)

# Freeze the pretrained model.
pipe.vae.requires_grad_(False)
pipe.text_encoder.requires_grad_(False)
pipe.unet.requires_grad_(False)

unet_total_before, unet_trainable_before = count_parameters(pipe.unet)

print("\n--- frozen UNet ---")
print("total parameters:", unet_total_before)
print("trainable parameters:", unet_trainable_before)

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

pipe.unet.add_adapter(lora_config)

unet_total_after, unet_trainable_after = count_parameters(pipe.unet)

print("\n--- UNet + LoRA ---")
print("LoRA rank:", LORA_RANK)
print("total parameters:", unet_total_after)
print("trainable parameters:", unet_trainable_after)

print(
    "trainable percent:",
    f"{100 * unet_trainable_after / unet_total_after:.4f}%",
)

print("\n--- examples of trainable parameters ---")

shown = 0

for name, parameter in pipe.unet.named_parameters():
    if parameter.requires_grad:
        print(name, tuple(parameter.shape))
        shown += 1

        if shown == 8:
            break