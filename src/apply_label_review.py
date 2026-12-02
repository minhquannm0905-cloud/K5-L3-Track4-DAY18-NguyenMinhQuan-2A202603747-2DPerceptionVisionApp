"""Apply documented test-label corrections before running test evaluation."""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path

from src.config import CLASSES, PROCESSED, ROOT


def main() -> None:
    manifest = ROOT / "docs" / "split-manifest.csv"
    correction_file = ROOT / "docs" / "label-corrections.csv"
    with correction_file.open(newline="", encoding="utf-8") as handle:
        corrections = {row["image"]: row for row in csv.DictReader(handle)}
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if fields is None:
        raise ValueError("Manifest trống")
    test_images = {row["image"] for row in rows if row["split"] == "test"}
    if not set(corrections) <= test_images:
        raise ValueError("Mọi correction phải trỏ đến một ảnh test.")
    for image, correction in corrections.items():
        if correction["reviewed_label"] not in CLASSES:
            raise ValueError(f"Nhãn không hợp lệ: {image}")
        row = next(row for row in rows if row["image"] == image and row["split"] == "test")
        if row["label"] != correction["original_label"]:
            raise ValueError(f"Nhãn gốc không khớp: {image}")
        current = PROCESSED / row["output"]
        target = PROCESSED / "test" / correction["reviewed_label"] / current.name
        if current != target:
            if target.exists():
                raise FileExistsError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            current.rename(target)
            row["label"] = correction["reviewed_label"]
            row["output"] = target.relative_to(PROCESSED).as_posix()
    for row in rows:
        if row["split"] == "test":
            row["label_review"] = "contact_sheet_reviewed"
    temporary = manifest.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, manifest)
    counts = Counter((row["split"], row["label"]) for row in rows)
    summary = {split: {label: counts[split, label] for label in CLASSES}
               for split in ("train", "val", "test")}
    (ROOT / "docs" / "data-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Đã soát {len(test_images)} ảnh test; sửa {len(corrections)} nhãn. Xem {correction_file}.")


if __name__ == "__main__":
    main()
