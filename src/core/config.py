"""Manifest loading and inexpensive input checks. Paths are repository-relative."""
import json
import math
import re
import tomllib
from pathlib import Path
from .context import ExperimentContext

ROOT = Path(__file__).resolve().parents[2]


def load_context(manifest, root=ROOT):
    root = Path(root).resolve()
    manifest = Path(manifest).resolve()
    with manifest.open("rb") as file:
        config = tomllib.load(file)
    name = config["experiment"]["name"]
    if not re.fullmatch(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", name):
        raise ValueError("Experiment name must be lowercase letters/digits with hyphens or underscores")
    if manifest.parent.name != name:
        raise ValueError("Manifest directory must match experiment.name")
    if not config["model"]["base_model"]:
        raise ValueError("model.base_model is required")
    training = config["training"]
    for section, keys in {"training": ["epochs", "max_steps", "batch_size", "gradient_accumulation_steps", "checkpoint_every"],
                          "lora": ["rank", "alpha"], "validation": ["inference_steps", "width", "height"]}.items():
        for key in keys:
            value = config[section][key]
            if type(value) is not int or value <= 0:
                raise ValueError(f"{section}.{key} must be a positive integer")
    if training["batch_size"] != 1:
        raise ValueError("Current aspect-ratio dataset requires batch_size=1 (no bucket-aware sampler yet)")
    if training.get("mixed_precision", "no") != "no":
        raise ValueError("Only float32 training is implemented; mixed_precision must be 'no'")
    for key in ["learning_rate", "weight_decay"]:
        value = training[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or (key == "learning_rate" and value == 0):
            raise ValueError(f"Invalid training.{key}")
    if type(training["seed"]) is not int:
        raise ValueError("training.seed must be an integer")
    if config["runtime"]["device"] not in {"auto", "cpu", "mps", "cuda"}:
        raise ValueError("Unknown runtime.device")
    for section, key in [("data", "metadata_file"), ("validation", "prompts")]:
        path = (root / config[section][key]).resolve()
        if not path.is_file():
            raise ValueError(f"Missing input: {path}")
        config[section][key] = str(path)
    metadata = Path(config["data"]["metadata_file"])
    records = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError("Dataset is empty")
    for record in records:
        if not record.get("text") or not (metadata.parent / record["file_name"]).is_file():
            raise ValueError(f"Missing image or caption: {record.get('file_name')}")
    if training["epochs"] * math.ceil(len(records) / training["gradient_accumulation_steps"]) < training["max_steps"]:
        raise ValueError("epochs is too small to reach max_steps")
    validation = config["validation"]
    if not prompts(config):
        raise ValueError("Validation prompts are empty")
    if not validation["seeds"] or any(type(seed) is not int for seed in validation["seeds"]):
        raise ValueError("validation.seeds must contain integers")
    if len(set(validation["seeds"])) != len(validation["seeds"]):
        raise ValueError("Validation seeds must be unique")
    if any(validation[k] % 8 for k in ["width", "height"]):
        raise ValueError("Validation dimensions must be divisible by 8")
    states = validation["states"]
    if not states or len(states) != len(set(states)) or any(s not in {"base", "final"} and not re.fullmatch(r"step-\d{6}", s) for s in states):
        raise ValueError("Validation states must be unique base/final/step-NNNNNN entries")
    for state in states:
        if state.startswith("step-"):
            step = int(state[5:])
            if step <= 0 or step > training["max_steps"] or step % training["checkpoint_every"]:
                raise ValueError(f"Validation checkpoint will not be produced: {state}")
    if not isinstance(validation["guidance_scale"], (int, float)) or not math.isfinite(validation["guidance_scale"]) or validation["guidance_scale"] < 0:
        raise ValueError("validation.guidance_scale must be finite and nonnegative")
    if any(m not in {"images", "weights", "summary"} for m in config["analysis"]["modules"]):
        raise ValueError("Unknown analysis module")
    return ExperimentContext(root, manifest, config)


def prompts(config):
    return [line.strip() for line in Path(config["validation"]["prompts"]).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
