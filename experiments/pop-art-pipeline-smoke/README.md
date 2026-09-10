# Pop-art pipeline smoke experiment

Purpose: prove that manifest loading, training, checkpoint saving, deterministic validation, and artifact-only analysis work together. Four updates are not enough to judge artwork/style learning.

Uses the current pop-art metadata and SD 1.5 with rank/alpha 4, float32, batch size 1, and four-microbatch gradient accumulation. Saves checkpoints at updates 2 and 4 and a final LoRA. Generates two prompts with seed 1337 for base, update 2, and final: six images total.

```bash
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml --dry-run
uv run python scripts/run_experiment.py experiments/pop-art-pipeline-smoke/manifest.toml
```

Expected results: two checkpoint directories, final weights, six validation PNGs, two image comparison sheets, weight statistics, summary, and run logs under `outputs/pop-art-pipeline-smoke/`.

See [the experiment guide](../README.md) for stage commands, overwrite behavior, and instructions to copy this experiment. Add selected measured findings here after a successful run; never commit generated model weights or images.

## Verified run — September 10, 2026

Completed on Apple Silicon MPS: four optimizer updates across 16 microbatches from the 70-image dataset, two checkpoints, final weights, six validation images, two comparison sheets, and all analysis reports. Training took about 36 seconds; validation took about 97 seconds on this machine. These timings are observations, not runtime guarantees.

The saved adapter contains 797,184 parameters. The final weights exactly match checkpoint step 4 (raw tensor delta norm 0). Independent analysis also completed successfully. The robot comparison visibly changes between base, step 2, and final; no claim of improved style quality follows from this short run.

A separate validation rerun reproduced all six PNGs byte-for-byte (SHA-256 comparison) on the same MPS environment. Nine automated tests pass, including stage isolation and preservation of alpha/rank scaling through a tiny LoRA save/load round trip.
