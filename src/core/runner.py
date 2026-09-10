"""Explicit sequential stages; importing this module never loads a model."""
import argparse
import contextlib
import importlib.metadata
import json
import platform
from pathlib import Path
import shutil
import sys
from datetime import datetime, timezone
from .config import load_context, prompts
from .runtime import write_json


class Tee:
    def __init__(self, stream, file):
        self.stream, self.file = stream, file

    def write(self, text):
        # Library loggers may retain this stream after its stage has ended.
        if not self.file.closed:
            self.file.write(text)
            self.file.flush()
        return self.stream.write(text)

    def flush(self):
        self.stream.flush()
        if not self.file.closed:
            self.file.flush()


def execute_stage(context, stage):
    # Lazy imports keep analysis and dry-run independent of the trainer.
    if stage == "train":
        from .training import train
        train(context)
    elif stage == "validate":
        from .validation import validate
        validate(context)
    else:
        from .analysis import analyze
        analyze(context)


def run(context, stage="all", overwrite=False):
    if stage not in {"all", "train", "validate", "analyze"}:
        raise ValueError(f"Unknown stage: {stage}")
    if context.output.is_symlink():
        raise ValueError("Experiment output must not be a symlink")
    if context.output.parent.resolve() != context.root / "outputs":
        raise ValueError("outputs must be a real repository directory")
    if stage in {"all", "train"} and context.output.exists() and any(context.output.iterdir()):
        if not overwrite:
            raise ValueError("Experiment output already exists; use a new name or --overwrite to delete it")
        shutil.rmtree(context.output)
    if stage in {"validate", "analyze"}:
        snapshot = context.logs / "resolved-config.json"
        if not snapshot.is_file() or json.loads(snapshot.read_text()) != context.config:
            raise ValueError("Manifest differs from saved run (or no run exists); use the original manifest or a new experiment")
        if (context.logs / "prompts.txt").read_text() != Path(context.config["validation"]["prompts"]).read_text():
            raise ValueError("Prompt contents changed since training; restore them or create a new experiment")
    if stage == "validate":
        from .validation import model_states
        model_states(context)  # Check prerequisites before replacing existing artifacts.
    if stage == "validate" and context.validation.exists() and any(context.validation.iterdir()):
        if not overwrite:
            raise ValueError("Validation already exists; --overwrite replaces validation and invalidates analysis")
        shutil.rmtree(context.validation)
        if context.analysis.exists():
            shutil.rmtree(context.analysis)
    for path in [context.checkpoints, context.final, context.validation, context.analysis, context.diagnostics, context.logs]:
        path.mkdir(parents=True, exist_ok=True)
    if stage in {"all", "train"}:
        write_json(context.logs / "resolved-config.json", context.config)
        shutil.copyfile(context.manifest, context.logs / "manifest.toml")
        shutil.copyfile(context.config["validation"]["prompts"], context.logs / "prompts.txt")
        versions = {name: importlib.metadata.version(name) for name in ["torch", "diffusers", "transformers", "peft", "safetensors"]}
        write_json(context.logs / "environment.json", {"python": platform.python_version(), "platform": platform.platform(), "packages": versions})
    for name in (["train", "validate", "analyze"] if stage == "all" else [stage]):
        status = {"stage": name, "started": datetime.now(timezone.utc).isoformat(), "status": "running"}
        write_json(context.logs / f"{name}-status.json", status)
        try:
            with (context.logs / f"{name}.log").open("a") as file:
                with contextlib.redirect_stdout(Tee(sys.stdout, file)), contextlib.redirect_stderr(Tee(sys.stderr, file)):
                    execute_stage(context, name)
            status["status"] = "complete"
        except Exception as error:
            status.update(status="failed", error=str(error))
            raise
        finally:
            status["finished"] = datetime.now(timezone.utc).isoformat()
            write_json(context.logs / f"{name}-status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--stage", choices=["all", "train", "validate", "analyze"], default="all")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and display workload without loading models")
    parser.add_argument("--overwrite", action="store_true", help="Delete this experiment's outputs for training, or validation/analysis for validation")
    args = parser.parse_args()
    try:
        context = load_context(args.manifest)
        print(f"Experiment: {context.name}\nOutput: {context.output}\nStage: {args.stage}")
        print(f"Training: {context.config['training']['max_steps']} optimizer updates maximum")
        settings = context.config["validation"]
        print(f"Validation: {len(prompts(context.config)) * len(settings['seeds']) * len(settings['states'])} images")
        if not args.dry_run:
            run(context, args.stage, args.overwrite)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.exit(2, f"error: {error}\n")
