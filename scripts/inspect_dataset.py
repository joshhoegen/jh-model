from jh_model.dataset import ArtDataset


dataset = ArtDataset()

print("samples:", len(dataset))

for index in range(5):
    sample = dataset[index]

    print(f"\n--- sample {index} ---")
    print("file:", sample["file_name"])
    print("caption:", sample["caption"])
    print("source:", sample["source_size"])
    print("bucket:", sample["bucket"])
    print(
        "tensor:",
        tuple(sample["pixel_values"].shape),
    )
    print(
        "range:",
        sample["pixel_values"].min().item(),
        "→",
        sample["pixel_values"].max().item(),
    )