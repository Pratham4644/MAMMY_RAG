
from pathlib import Path
from PIL import Image, ImageDraw
import math

folder = Path("reports/page_previews")
output = Path("reports/preview_contact_sheet.png")

files = [
    "Pregnancy_Book_2024_page_6.png",
    "Pregnancy_Book_2024_page_32.png",
    "BNS-042_Block-2_page_93.png",
    "4299609646262586_page_1.png",
    "MCPC-2nd-ed_page_224.png",
]

thumb_w, thumb_h = 600, 780
label_h = 45
gap = 20
columns = 2
rows = math.ceil(len(files) / columns)

sheet = Image.new(
    "RGB",
    (columns * (thumb_w + gap) + gap,
     rows * (thumb_h + label_h + gap) + gap),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, filename in enumerate(files):
    path = folder / filename

    if not path.exists():
        print(f"Missing: {path}")
        continue

    img = Image.open(path).convert("RGB")
    img.thumbnail((thumb_w, thumb_h))

    x = gap + (i % columns) * (thumb_w + gap)
    y = gap + (i // columns) * (thumb_h + label_h + gap)

    sheet.paste(img, (x, y))
    draw.text(
        (x, y + thumb_h + 8),
        filename,
        fill="black"
    )

sheet.save(output)

print(f"\nContact sheet saved: {output.resolve()}")
