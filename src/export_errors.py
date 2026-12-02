"""Copy every wrong test prediction to docs/errors/ with truth, prediction and confidence drawn on it."""
from __future__ import annotations

import csv
import shutil

from PIL import Image, ImageDraw, ImageOps

from src.config import ROOT

SIZE = (360, 300)
COLS = 4


def main() -> None:
    predictions = ROOT / "docs" / "test-predictions.csv"
    if not predictions.is_file():
        raise FileNotFoundError("Chạy python -m src.evaluate --split test trước.")
    with predictions.open(newline="", encoding="utf-8") as handle:
        errors = [row for row in csv.DictReader(handle) if row["correct"] == "False"]
    output = ROOT / "docs" / "errors"
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    # Accepted errors first: they are the ones the app would actually show to the user.
    errors.sort(key=lambda row: (row["accepted"] != "True", -float(row["confidence"])))
    tiles = []
    for index, row in enumerate(errors, start=1):
        status = "APP GOI Y SAI" if row["accepted"] == "True" else "app tu choi"
        caption = f"{index:02d} that={row['truth']} doan={row['prediction']} {float(row['confidence']):.2f} | {status}"
        with Image.open(ROOT / row["image"]) as image:
            tile = ImageOps.pad(ImageOps.exif_transpose(image).convert("RGB"), SIZE, color="white")
        canvas = Image.new("RGB", (SIZE[0], SIZE[1] + 26), "white")
        canvas.paste(tile, (0, 0))
        ImageDraw.Draw(canvas).text((6, SIZE[1] + 7), caption, fill="red" if row["accepted"] == "True" else "black")
        name = f"{index:02d}_{row['truth']}_as_{row['prediction']}.jpg"
        canvas.save(output / name, quality=90)
        tiles.append(canvas)
        print(f"{name}: {row['image']} ({status})")
    if tiles:
        rows = (len(tiles) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * SIZE[0], rows * (SIZE[1] + 26)), "white")
        for index, tile in enumerate(tiles):
            sheet.paste(tile, ((index % COLS) * SIZE[0], (index // COLS) * (SIZE[1] + 26)))
        sheet.save(output / "all-errors.jpg", quality=88)
    print(f"{len(errors)} lỗi -> {output}")


if __name__ == "__main__":
    main()
