"""Select five Kaggle classes and split near-duplicate groups reproducibly."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from PIL import Image, ImageOps

from src.config import CLASSES, KAGGLE, PROCESSED, ROOT

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = list(ImageOps.exif_transpose(image).convert("L").resize((9, 8)).get_flattened_data())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | (pixels[y * 9 + x] > pixels[y * 9 + x + 1])
    return value


def select_images(root: Path, label: str, limit: int) -> list[Path]:
    base = root / label
    if not base.is_dir():
        raise ValueError(f"Thiếu lớp Kaggle: {base}")
    paths = sorted((p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS),
                   key=lambda p: hashlib.sha256(p.relative_to(base).as_posix().encode()).hexdigest())
    unique = {}
    for path in paths:
        unique.setdefault(digest(path), path)
    selected = list(unique.values())[:limit]
    if len(selected) < 30:
        raise ValueError(f"{label}: cần ít nhất 30 ảnh khác nhau, hiện có {len(selected)}")
    return selected


def similar_groups(paths: list[Path]) -> list[list[Path]]:
    """Keep visually similar images together; dHash is only a leakage heuristic."""
    hashes = [dhash(path) for path in paths]
    parent = list(range(len(paths)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i in range(len(paths)):
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() <= 4:
                parent[find(i)] = find(j)
    groups = {}
    for i, path in enumerate(paths):
        groups.setdefault(find(i), []).append(path)
    return list(groups.values())


def prepare(limit: int, kaggle_root: Path) -> None:
    if PROCESSED.exists():
        raise FileExistsError(f"{PROCESSED} đã tồn tại. Kiểm tra trước khi tạo lại.")
    if limit < 30:
        raise ValueError("--max-kaggle-per-class phải ít nhất 30")
    plan = []
    seen_bytes = {}
    for label in CLASSES:
        selected = select_images(kaggle_root, label, limit)
        for image in selected:
            key = digest(image)
            if key in seen_bytes:
                raise ValueError(f"Ảnh trùng giữa các lớp: {image} và {seen_bytes[key]}")
            seen_bytes[key] = image
        groups = similar_groups(selected)
        groups.sort(key=lambda group: hashlib.sha256(group[0].relative_to(kaggle_root).as_posix().encode()).hexdigest())
        if len(groups) < 3:
            raise ValueError(f"{label}: không đủ nhóm độc lập cho train/val/test")
        n_test = max(1, round(len(groups) * 0.15))
        n_val = max(1, round(len(groups) * 0.15))
        for index, group in enumerate(groups):
            split = "test" if index < n_test else "val" if index < n_test + n_val else "train"
            for image in group:
                plan.append((image, label, f"{label}_{index:04d}", split))
    PROCESSED.mkdir(parents=True)
    manifest = ROOT / "docs" / "split-manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "image", "label", "near_duplicate_group", "split", "output", "label_review"])
        for image, label, group, split in plan:
            relative = image.relative_to(kaggle_root)
            name = hashlib.sha256(relative.as_posix().encode()).hexdigest()[:16] + image.suffix.lower()
            destination = PROCESSED / split / label / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, destination)
            writer.writerow(["Kaggle Garbage Classification V2", relative.as_posix(), label, group, split,
                             destination.relative_to(PROCESSED).as_posix(), "unreviewed"])
    summary = {split: {label: sum(row[1] == label and row[3] == split for row in plan) for label in CLASSES}
               for split in ("train", "val", "test")}
    (ROOT / "docs" / "data-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Manifest: {manifest}")
    print("Nhãn đang kế thừa từ Kaggle; cần soát ảnh test và ghi lại việc sửa nhãn trước khi đo.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-kaggle-per-class", type=int, default=100)
    parser.add_argument("--kaggle-root", type=Path, default=KAGGLE,
                        help="Thư mục original chứa 5 lớp; mặc định data/kaggle")
    args = parser.parse_args()
    prepare(args.max_kaggle_per_class, args.kaggle_root.resolve())
