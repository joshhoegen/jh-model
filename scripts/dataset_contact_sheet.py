from pathlib import Path
from PIL import Image, ImageDraw

SOURCE = Path("data/raw/pop-art")
OUTPUT = Path("outputs/dataset-contact-sheet.jpg")

THUMBNAIL_SIZE = (220, 220)
COLUMNS = 5
LABEL_HEIGHT = 35

files = sorted(
    path
    for path in SOURCE.iterdir()
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
)

rows = (len(files) + COLUMNS - 1) // COLUMNS

cell_width = THUMBNAIL_SIZE[0]
cell_height = THUMBNAIL_SIZE[1] + LABEL_HEIGHT

sheet = Image.new(
    "RGB",
    (COLUMNS * cell_width, rows * cell_height),
    "white",
)

draw = ImageDraw.Draw(sheet)

for index, path in enumerate(files):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail(THUMBNAIL_SIZE)

        column = index % COLUMNS
        row = index // COLUMNS

        x = column * cell_width
        y = row * cell_height

        image_x = x + (cell_width - image.width) // 2
        image_y = y + (THUMBNAIL_SIZE[1] - image.height) // 2

        sheet.paste(image, (image_x, image_y))

        draw.text(
            (x + 4, y + THUMBNAIL_SIZE[1] + 4),
            path.name[:32],
            fill="black",
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT, quality=90)

print(f"images: {len(files)}")
print(f"saved: {OUTPUT}")