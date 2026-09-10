"""Deterministic prompt/seed comparisons, independently runnable from training."""
import gc
from .config import prompts
from .runtime import select_device, write_json

WEIGHTS = "pytorch_lora_weights.safetensors"


def model_states(context):
    states = {}
    for name in context.config["validation"]["states"]:
        path = None if name == "base" else (context.final if name == "final" else context.checkpoints / name)
        if path is not None and not (path / WEIGHTS).is_file():
            raise ValueError(f"Missing weights for validation: {path}")
        states[name] = path
    return states


def validate(context):
    import torch
    from diffusers import StableDiffusionPipeline
    states = model_states(context)
    settings = context.config["validation"]
    device = select_device(context.config["runtime"]["device"])
    pipe = StableDiffusionPipeline.from_pretrained(context.config["model"]["base_model"], torch_dtype=torch.float32)
    pipe.to(device)
    pipe.enable_attention_slicing()
    records = []
    for state, path in states.items():
        if path is not None:
            pipe.load_lora_weights(path, weight_name=WEIGHTS)
        directory = context.validation / state
        directory.mkdir(parents=True, exist_ok=True)
        for index, prompt in enumerate(prompts(context.config), 1):
            for seed in settings["seeds"]:
                # Each comparison begins with identical random noise.
                generator = torch.Generator(device="cpu").manual_seed(seed)
                image = pipe(prompt=prompt, generator=generator,
                             width=settings["width"], height=settings["height"],
                             num_inference_steps=settings["inference_steps"],
                             guidance_scale=settings["guidance_scale"]).images[0]
                target = directory / f"prompt-{index:02d}-seed-{seed}.png"
                image.save(target)
                records.append({"state": state, "prompt_index": index, "prompt": prompt,
                                "seed": seed, "image": str(target.relative_to(context.output))})
                print(f"saved validation: {target}", flush=True)
        if path is not None:
            pipe.unload_lora_weights()
    write_json(context.validation / "index.json", {"device": str(device), "settings": settings, "images": records})
    del pipe
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
