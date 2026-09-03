from pathlib import Path
from collections import Counter

from PIL import Image


IMAGES_DIR = Path("data/training/pop-art-v1/images")

BUCKETS = [
    (512, 512),
    (448, 576),
    (384, 640),
    (576, 448),
    (640, 384),
]

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def aspect_ratio(size):
    width, height = size
    return width / height


def choose_bucket(image_size):
    image_ratio = aspect_ratio(image_size)

    return min(
        BUCKETS,
        key=lambda bucket: abs(
            aspect_ratio(bucket) - image_ratio
        ),
    )


def main():
    counts = Counter()

    image_paths = sorted(
        path
        for path in IMAGES_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in VALID_EXTENSIONS
    )

    for path in image_paths:
        with Image.open(path) as image:
            source_size = image.size

        bucket = choose_bucket(source_size)
        counts[bucket] += 1

        print(
            f"{path.name}: "
            f"{source_size[0]}x{source_size[1]} "
            f"→ {bucket[0]}x{bucket[1]}"
        )

    print("\n--- bucket counts ---")

    for bucket in BUCKETS:
        print(
            f"{bucket[0]}x{bucket[1]}: "
            f"{counts[bucket]}"
        )


if __name__ == "__main__":
    main()