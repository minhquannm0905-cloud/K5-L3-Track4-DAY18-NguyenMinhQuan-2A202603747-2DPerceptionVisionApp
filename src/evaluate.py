"""Select an abstention threshold on val; measure the locked model on test."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

from src.config import CLASSES, MODEL, PROCESSED, ROOT, THRESHOLD

# Fixed on val before the single test run. 0.85 (first rule) gave threshold 0.50 and
# ~99% coverage on val, so the app almost never abstained; 0.95 makes abstention real.
TARGET_ACCEPTED_ACCURACY = 0.95


def predictions(model, split: str):
    rows = []
    for truth in CLASSES:
        for image in sorted((PROCESSED / split / truth).glob("*")):
            if not image.is_file():
                continue
            result = model.predict(str(image), imgsz=224, verbose=False)[0]
            if result.probs is None:
                raise RuntimeError("Checkpoint không phải model classification.")
            predicted = result.names[result.probs.top1]
            confidence = float(result.probs.top1conf)
            rows.append((image, truth, predicted, confidence))
    if not rows:
        raise ValueError(f"Không có ảnh trong split {split}.")
    return rows


def sweep(rows):
    table = []
    for i in range(50, 96, 5):
        threshold = i / 100
        accepted = [row for row in rows if row[3] >= threshold]
        accuracy = sum(row[1] == row[2] for row in accepted) / len(accepted) if accepted else None
        table.append({"threshold": threshold, "coverage": len(accepted) / len(rows), "accepted_accuracy": accuracy})
    return table


def choose_threshold(rows):
    # Lowest threshold (= maximum coverage) whose accepted decisions reach the target accuracy.
    # If the small val set cannot support this, abstain on every image.
    for item in sweep(rows):
        if item["accepted_accuracy"] is not None and item["accepted_accuracy"] >= TARGET_ACCEPTED_ACCURACY:
            return item["threshold"]
    return 1.0


def metrics(rows, threshold):
    correct = sum(truth == predicted for _, truth, predicted, _ in rows)
    accepted = [row for row in rows if row[3] >= threshold]
    per_class = {}
    for label in CLASSES:
        tp = sum(truth == label and predicted == label for _, truth, predicted, _ in rows)
        fp = sum(truth != label and predicted == label for _, truth, predicted, _ in rows)
        fn = sum(truth == label and predicted != label for _, truth, predicted, _ in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": sum(row[1] == label for row in rows)}
    return {
        "images": len(rows),
        "accuracy": correct / len(rows),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(CLASSES),
        "coverage": len(accepted) / len(rows),
        "accepted_accuracy": sum(row[1] == row[2] for row in accepted) / len(accepted) if accepted else None,
        "errors": len(rows) - correct,
        "per_class": per_class,
        "true_counts": dict(Counter(row[1] for row in rows)),
        "confusion_matrix": {truth: {pred: sum(r[1] == truth and r[2] == pred for r in rows) for pred in CLASSES}
                             for truth in CLASSES},
        "threshold_sweep": sweep(rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--force", action="store_true", help="Cho phép đo lại test (chỉ dùng khi tái tạo, không để chọn cấu hình)")
    args = parser.parse_args()
    if args.split == "test" and (ROOT / "docs" / "test-metrics.json").exists() and not args.force:
        raise FileExistsError("Test đã được đo. Không đo lại để chọn cấu hình; dùng --force chỉ khi tái tạo số liệu.")
    if not MODEL.is_file():
        raise FileNotFoundError(f"Chưa có checkpoint: {MODEL}")
    if args.split == "test":
        manifest = ROOT / "docs" / "split-manifest.csv"
        with manifest.open(newline="", encoding="utf-8") as handle:
            unreviewed = [row["image"] for row in csv.DictReader(handle)
                          if row["split"] == "test" and row["label_review"] != "contact_sheet_reviewed"]
        if unreviewed:
            raise ValueError(f"Còn {len(unreviewed)} nhãn test chưa được soát.")
    from ultralytics import YOLO

    model = YOLO(str(MODEL))
    rows = predictions(model, args.split)
    if args.split == "val":
        threshold = choose_threshold(rows)
        THRESHOLD.write_text(json.dumps({"threshold": threshold, "source": "val", "criterion": f"accepted accuracy >= {TARGET_ACCEPTED_ACCURACY}, maximum coverage"}, indent=2), encoding="utf-8")
    else:
        if not THRESHOLD.is_file():
            raise FileNotFoundError("Chạy --split val để chốt ngưỡng trước khi đo test.")
        threshold = json.loads(THRESHOLD.read_text(encoding="utf-8"))["threshold"]
    report = {"split": args.split, "threshold": threshold, **metrics(rows, threshold)}
    output = ROOT / "docs" / f"{args.split}-metrics.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with (ROOT / "docs" / f"{args.split}-predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "truth", "prediction", "confidence", "accepted", "correct"])
        for image, truth, prediction, confidence in rows:
            writer.writerow([image.relative_to(ROOT).as_posix(), truth, prediction, f"{confidence:.5f}", confidence >= threshold, truth == prediction])
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved {output}. Inspect false rows in docs/{args.split}-predictions.csv.")


if __name__ == "__main__":
    main()
