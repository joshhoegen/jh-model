from pathlib import Path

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


def retained_fraction(image_size, bucket):
    image_ratio = aspect_ratio(image_size)
    bucket_ratio = aspect_ratio(bucket)

    if image_ratio > bucket_ratio:
        # Source is relatively wider than the bucket.
        return bucket_ratio / image_ratio

    # Source is relatively taller than the bucket.
    return image_ratio / bucket_ratio


def main():
    results = []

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
        retained = retained_fraction(source_size, bucket)
        cropped = 1 - retained

        results.append(
            {
                "name": path.name,
                "source": source_size,
                "bucket": bucket,
                "retained": retained,
                "cropped": cropped,
            }
        )

    results.sort(
        key=lambda result: result["cropped"],
        reverse=True,
    )

    print("--- worst crop matches ---")

    for result in results[:10]:
        source_width, source_height = result["source"]
        bucket_width, bucket_height = result["bucket"]

        print(
            f"{result['name']}: "
            f"{source_width}x{source_height} "
            f"→ {bucket_width}x{bucket_height} | "
            f"cropped={result['cropped'] * 100:.1f}%"
        )

    average_crop = (
        sum(result["cropped"] for result in results)
        / len(results)
    )

    worst_crop = max(
        result["cropped"]
        for result in results
    )

    print("\n--- summary ---")
    print(f"average crop: {average_crop * 100:.1f}%")
    print(f"worst crop:   {worst_crop * 100:.1f}%")


if __name__ == "__main__":
    main()