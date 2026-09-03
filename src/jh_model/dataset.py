import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor


BUCKETS = [
    (512, 512),
    (448, 576),
    (384, 640),
    (576, 448),
    (640, 384),
]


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


def resize_and_center_crop(image, target_size):
    target_width, target_height = target_size
    source_width, source_height = image.size

    scale = max(
        target_width / source_width,
        target_height / source_height,
    )

    resized_width = round(source_width * scale)
    resized_height = round(source_height * scale)

    image = image.resize(
        (resized_width, resized_height),
        Image.Resampling.LANCZOS,
    )

    left = (resized_width - target_width) // 2
    top = (resized_height - target_height) // 2

    return image.crop(
        (
            left,
            top,
            left + target_width,
            top + target_height,
        )
    )


class ArtDataset(Dataset):
    def __init__(
        self,
        metadata_file="data/metadata.pop-art-v1.jsonl",
    ):
        self.metadata_file = Path(metadata_file)
        self.data_root = self.metadata_file.parent

        with self.metadata_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            self.records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image_path = (
            self.data_root
            / record["file_name"]
        )

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            source_size = image.size
            bucket = choose_bucket(source_size)

            image = resize_and_center_crop(
                image,
                bucket,
            )

            pixel_values = (
                pil_to_tensor(image).float()
                / 255.0
            )

        pixel_values = (
            pixel_values * 2.0 - 1.0
        )

        return {
            "pixel_values": pixel_values,
            "caption": record["text"],
            "file_name": record["file_name"],
            "source_size": source_size,
            "bucket": bucket,
        }