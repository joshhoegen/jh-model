Generate jsonl
```
uv run python scripts/bootstrap_metadata.py
```

Validate dataset
```
uv run python scripts/validate_dataset.py
```

Inspect & compare
```
uv run python scripts/inspect_sd15.py

uv run python scripts/inspect_lora.py

uv run python scripts/compare_lora_rank.py
```