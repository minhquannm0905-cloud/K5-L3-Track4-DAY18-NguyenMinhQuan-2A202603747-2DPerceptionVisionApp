"""Create contact sheets to inspect inherited Kaggle labels before test evaluation."""
from __future__ import annotations

import csv
from collections import defaultdict

from PIL import Image, ImageDraw, ImageOps

from src.config import CLASSES, PROCESSED, ROOT

CELL_W, CELL_H = 220, 190
COLS = 5


def main() -> None:
    manifest = ROOT / "docs" / "split-manifest.csv"
    if not manifest.is_file():
        raise FileNotFoundError("Chạy src.prepare_data trước.")
    rows = defaultdict(list)
    with manifest.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "test":
                rows[row["label"]].append(row)
    output_dir = ROOT / "docs" / "review_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    for label in CLASSES:
        items = sorted(rows[label], key=lambda row: row["image"])
        height = ((len(items) + COLS - 1) // COLS) * CELL_H
        sheet = Image.new("RGB", (COLS * CELL_W, height), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(items):
            x, y = (index % COLS) * CELL_W, (index // COLS) * CELL_H
            path = PROCESSED / row["output"]
            with Image.open(path) as image:
                preview = ImageOps.contain(ImageOps.exif_transpose(image).convert("RGB"), (CELL_W - 12, CELL_H - 36))
                sheet.paste(preview, (x + (CELL_W - preview.width) // 2, y + 4))
            draw.text((x + 6, y + CELL_H - 27), f"{index + 1:02d}: {row['image'].split('/')[-1]}", fill="black")
        destination = output_dir / f"{label}.jpg"
        sheet.save(destination, quality=88)
        print(f"{label}: {len(items)} ảnh -> {destination}")


if __name__ == "__main__":
    main()
