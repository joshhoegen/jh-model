import torch
from torch.utils.data import DataLoader

from jh_model.dataset import ArtDataset


dataset = ArtDataset()

generator = torch.Generator()
generator.manual_seed(1337)

dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    num_workers=0,
    generator=generator,
)

print("dataset samples:", len(dataset))
print("dataloader batches:", len(dataloader))


for step, batch in enumerate(dataloader):
    print(f"\n--- batch {step} ---")

    print(
        "pixel tensor:",
        tuple(batch["pixel_values"].shape),
    )

    print(
        "caption:",
        batch["caption"][0],
    )

    print(
        "file:",
        batch["file_name"][0],
    )

    if step == 4:
        break