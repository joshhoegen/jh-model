from pathlib import Path
import json
import re

DATASET_DIR = Path("data/training/pop-art-v1")
IMAGES_DIR = DATASET_DIR / "images"
METADATA_FILE = DATASET_DIR / "metadata.jsonl"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
DATA_ROOT = Path("data")

def natural_sort_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def load_existing_metadata():
    if not METADATA_FILE.exists():
        return {}

    records = {}

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {METADATA_FILE}"
                ) from error

            file_name = record.get("file_name")

            if not file_name:
                raise ValueError(
                    f"Missing file_name on line {line_number} of {METADATA_FILE}"
                )

            records[file_name] = record

    return records


def main():
    if not IMAGES_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGES_DIR}")

    image_paths = sorted(
        (
            path
            for path in IMAGES_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS
        ),
        key=natural_sort_key,
    )

    existing_records = load_existing_metadata()

    records = []
    added = 0
    preserved = 0

    for image_path in image_paths:
        file_name = image_path.relative_to(DATA_ROOT).as_posix()

        if file_name in existing_records:
            record = existing_records[file_name]
            preserved += 1
        else:
            record = {
                "file_name": file_name,
                "text": "jhpop, ",
            }
            added += 1

        records.append(record)

    with METADATA_FILE.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"images found:      {len(image_paths)}")
    print(f"records preserved: {preserved}")
    print(f"records added:     {added}")
    print(f"metadata written:  {METADATA_FILE}")


if __name__ == "__main__":
    main()