"""Reports from existing artifacts only; no training or diffusion pipelines."""
import json
from .runtime import write_json
from .validation import WEIGHTS


def compare_images(context):
    from PIL import Image, ImageDraw
    index = json.loads((context.validation / "index.json").read_text())
    groups = {}
    for record in index["images"]:
        groups.setdefault((record["prompt_index"], record["seed"]), []).append(record)
    for (prompt_index, seed), records in groups.items():
        width, height = 256, 300
        sheet = Image.new("RGB", (width * len(records), height), "white")
        draw = ImageDraw.Draw(sheet)
        for column, record in enumerate(records):
            with Image.open(context.output / record["image"]) as source:
                source.thumbnail((256, 256))
                sheet.paste(source, (column * width, 40))
            draw.text((column * width + 8, 8), record["state"], fill="black")
        sheet.save(context.analysis / f"comparison-prompt-{prompt_index:02d}-seed-{seed}.png")


def compare_weights(context):
    import torch
    from safetensors.torch import load_file
    paths = sorted(context.checkpoints.glob(f"step-*/{WEIGHTS}"))
    if (context.final / WEIGHTS).is_file():
        paths.append(context.final / WEIGHTS)
    if not paths:
        raise ValueError("No saved LoRA weights found")
    result = []
    previous = None
    for path in paths:
        tensors = load_file(str(path), device="cpu")
        vector = torch.cat([tensors[key].float().flatten() for key in sorted(tensors)])
        entry = {"state": path.parent.name, "parameters": vector.numel(),
                 "l2_norm": vector.norm().item(), "max_absolute": vector.abs().max().item()}
        if previous is not None:
            if tensors.keys() != previous.keys() or any(tensors[k].shape != previous[k].shape for k in tensors):
                raise ValueError("Checkpoint tensor names/shapes differ")
            delta = torch.cat([(tensors[k].float() - previous[k].float()).flatten() for k in sorted(tensors)])
            entry["delta_l2_from_previous"] = delta.norm().item()
        result.append(entry)
        previous = tensors
    write_json(context.analysis / "weights.json", result)


def summarize(context):
    loss_path = context.logs / "loss.json"
    losses = json.loads(loss_path.read_text()) if loss_path.exists() else []
    index_path = context.validation / "index.json"
    images = json.loads(index_path.read_text())["images"] if index_path.exists() else []
    summary = {"experiment": context.name, "optimizer_updates": len(losses),
               "validation_images": len(images), "checkpoints": [p.parent.name for p in sorted(context.checkpoints.glob(f"*/{WEIGHTS}"))],
               "final_weights": (context.final / WEIGHTS).is_file()}
    write_json(context.analysis / "summary.json", summary)
    (context.analysis / "summary.md").write_text(
        f"# {context.name}\n\nOptimizer updates: {len(losses)}\n\nValidation images: {len(images)}\n\n"
        "Loss records contain the last microbatch loss at each optimizer update, not a validation metric.\n\n"
        "Weight statistics compare raw adapter tensors; their norms do not measure visual quality.\n\n"
        "This smoke experiment checks the pipeline, not model quality.\n")


MODULES = {"images": compare_images, "weights": compare_weights, "summary": summarize}


def analyze(context):
    context.analysis.mkdir(parents=True, exist_ok=True)
    for name in context.config["analysis"]["modules"]:
        MODULES[name](context)
        print(f"analysis complete: {name}", flush=True)
