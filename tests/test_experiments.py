import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from core.config import ROOT, load_context
from core.runner import run


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        directory = self.root / "experiments/pop-art-pipeline-smoke"
        directory.mkdir(parents=True)
        self.manifest = directory / "manifest.toml"
        self.manifest.write_text((ROOT / "experiments/pop-art-pipeline-smoke/manifest.toml").read_text())
        (directory / "prompts.txt").write_text("a robot\na tree\n")
        data = self.root / "data"
        data.mkdir()
        (data / "image.png").touch()
        (data / "metadata.pop-art-v1.jsonl").write_text(
            '\n'.join(json.dumps({"file_name": "image.png", "text": "art"}) for _ in range(16)))

    def context(self):
        return load_context(self.manifest, root=self.root)

    def test_paths_and_unsafe_name(self):
        context = self.context()
        self.assertEqual(context.final, self.root / "outputs/pop-art-pipeline-smoke/final")
        self.manifest.write_text(self.manifest.read_text().replace('name = "pop-art-pipeline-smoke"', 'name = "../escape"'))
        with self.assertRaises(ValueError):
            self.context()

    def test_full_order_and_analysis_isolation(self):
        context = self.context()
        with patch("core.runner.execute_stage") as execute:
            run(context)
            self.assertEqual([c.args[1] for c in execute.call_args_list], ["train", "validate", "analyze"])
            execute.reset_mock()
            run(context, "analyze")
            execute.assert_called_once_with(context, "analyze")

    def test_overwrite_protects_existing_run(self):
        context = self.context()
        context.output.mkdir(parents=True)
        sentinel = context.output / "keep.txt"
        sentinel.write_text("keep")
        with self.assertRaises(ValueError), patch("core.runner.execute_stage") as execute:
            run(context)
        execute.assert_not_called()
        self.assertEqual(sentinel.read_text(), "keep")
        with patch("core.runner.execute_stage"):
            run(context, "train", overwrite=True)
        self.assertFalse(sentinel.exists())

    def test_missing_image_rejected_without_loading_models(self):
        (self.root / "data/image.png").unlink()
        with self.assertRaises(ValueError):
            self.context()

    def test_failed_stage_stops_pipeline(self):
        context = self.context()
        with patch("core.runner.execute_stage", side_effect=RuntimeError("failure")) as execute:
            with self.assertRaises(RuntimeError):
                run(context)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(json.loads((context.logs / "train-status.json").read_text())["status"], "failed")

    def test_changed_manifest_rejected_for_existing_run(self):
        context = self.context()
        with patch("core.runner.execute_stage"):
            run(context, "train")
        self.manifest.write_text(self.manifest.read_text().replace("rank = 4", "rank = 8"))
        with self.assertRaises(ValueError), patch("core.runner.execute_stage") as execute:
            run(self.context(), "validate")
        execute.assert_not_called()

    def test_validation_isolated_and_prompt_changes_preserve_artifacts(self):
        context = self.context()
        with patch("core.runner.execute_stage"):
            run(context, "train")
        for directory in [context.checkpoints / "step-000002", context.final]:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "pytorch_lora_weights.safetensors").touch()
        with patch("core.runner.execute_stage") as execute:
            run(context, "validate")
            execute.assert_called_once_with(context, "validate")
        sentinel = context.validation / "keep.png"
        sentinel.write_text("keep")
        Path(context.config["validation"]["prompts"]).write_text("changed prompt")
        with self.assertRaises(ValueError):
            run(context, "validate", overwrite=True)
        self.assertTrue(sentinel.exists())

    def test_unsaved_checkpoint_rejected(self):
        self.manifest.write_text(self.manifest.read_text().replace('"step-000002"', '"step-000003"'))
        with self.assertRaises(ValueError):
            self.context()

    def test_lora_save_preserves_alpha_scaling(self):
        from diffusers import UNet2DConditionModel, StableDiffusionPipeline
        from peft import LoraConfig
        from core.training import save_lora
        model = UNet2DConditionModel(
            sample_size=8, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(32,), down_block_types=("CrossAttnDownBlock2D",),
            up_block_types=("CrossAttnUpBlock2D",), cross_attention_dim=32,
            attention_head_dim=8)
        model.add_adapter(LoraConfig(r=2, lora_alpha=4, target_modules=["to_q"]))
        save_lora(model, self.root / "weights")
        state, alphas, metadata = StableDiffusionPipeline.lora_state_dict(
            self.root / "weights", return_lora_metadata=True)
        model.delete_adapters("default")
        StableDiffusionPipeline.load_lora_into_unet(state, network_alphas=alphas,
                                                   unet=model, metadata=metadata)
        adapter = next(iter(model.peft_config.values()))
        self.assertEqual(adapter.r, 2)
        self.assertEqual(adapter.lora_alpha, 4)


if __name__ == "__main__":
    unittest.main()
