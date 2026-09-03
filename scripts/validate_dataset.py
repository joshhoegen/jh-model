from pathlib import Path
from collections import Counter
from PIL import Image
import json

METADATA_FILE = Path("data/metadata.pop-art-v1.jsonl")
DATA_ROOT = METADATA_FILE.parent
IMAGES_DIR = DATA_ROOT / "training/pop-art-v1/images"

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
TRIGGER = "jhpop"


def load_metadata():
    records = []

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}"
                ) from error

            records.append(record)

    return records


def main():
    records = load_metadata()

    image_paths = {
        path.relative_to(DATA_ROOT).as_posix(): path
        for path in IMAGES_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    }

    metadata_names = [
        record.get("file_name")
        for record in records
    ]

    missing_files = []
    missing_captions = []
    missing_trigger = []
    unreadable_images = []
    dimensions = []

    for record in records:
        file_name = record.get("file_name")
        text = record.get("text", "").strip()

        if not file_name or file_name not in image_paths:
            missing_files.append(file_name)
            continue

        if not text:
            missing_captions.append(file_name)

        if TRIGGER not in text.lower():
            missing_trigger.append(file_name)

        path = image_paths[file_name]

        try:
            with Image.open(path) as image:
                image.verify()

            with Image.open(path) as image:
                width, height = image.size
                dimensions.append(
                    (file_name, width, height)
                )

        except Exception as error:
            unreadable_images.append(
                (file_name, str(error))
            )

    duplicate_metadata = [
        file_name
        for file_name, count
        in Counter(metadata_names).items()
        if file_name and count > 1
    ]

    metadata_set = {
        name
        for name in metadata_names
        if name
    }

    images_without_metadata = sorted(
        set(image_paths) - metadata_set
    )

    portrait = sum(
        1
        for _, width, height in dimensions
        if height > width
    )

    landscape = sum(
        1
        for _, width, height in dimensions
        if width > height
    )

    square = sum(
        1
        for _, width, height in dimensions
        if width == height
    )

    smallest = min(
        dimensions,
        key=lambda item: min(item[1], item[2]),
        default=None,
    )

    print(f"image files:             {len(image_paths)}")
    print(f"metadata records:        {len(records)}")
    print(f"portrait:                {portrait}")
    print(f"landscape:               {landscape}")
    print(f"square:                  {square}")

    if smallest:
        print(
            "smallest image:          "
            f"{smallest[0]} "
            f"({smallest[1]}x{smallest[2]})"
        )

    print(f"missing files:           {len(missing_files)}")
    print(f"images without metadata: {len(images_without_metadata)}")
    print(f"missing captions:        {len(missing_captions)}")
    print(f"missing trigger:         {len(missing_trigger)}")
    print(f"duplicate metadata:      {len(duplicate_metadata)}")
    print(f"unreadable images:       {len(unreadable_images)}")

    problems = {
        "missing files": missing_files,
        "images without metadata": images_without_metadata,
        "missing captions": missing_captions,
        "missing trigger": missing_trigger,
        "duplicate metadata": duplicate_metadata,
        "unreadable images": unreadable_images,
    }

    for name, values in problems.items():
        if values:
            print(f"\n{name}:")

            for value in values:
                print(f"  {value}")


if __name__ == "__main__":
    main()