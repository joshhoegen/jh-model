from diffusers import StableDiffusionPipeline
import torch

MODEL_ID = "runwayml/stable-diffusion-v1-5"

print("Loading pipeline...")
pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
)

print("\nLoaded.")
print("model id:", MODEL_ID)
print("device target: mps")

print("\n--- components ---")
print("tokenizer:", type(pipe.tokenizer).__name__)
print("text_encoder:", type(pipe.text_encoder).__name__)
print("vae:", type(pipe.vae).__name__)
print("unet:", type(pipe.unet).__name__)
print("scheduler:", type(pipe.scheduler).__name__)

print("\n--- selected config values ---")
print("unet sample_size:", pipe.unet.config.sample_size)
print("vae scaling_factor:", pipe.vae.config.scaling_factor)
print("tokenizer model_max_length:", pipe.tokenizer.model_max_length)

print("\nDone.")