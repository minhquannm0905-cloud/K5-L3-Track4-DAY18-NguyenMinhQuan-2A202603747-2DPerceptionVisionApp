"""Fine-tune a small YOLO classification model on the prepared data."""
from __future__ import annotations

import argparse
import shutil

from src.config import MODEL, PROCESSED, ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=224)
    args = parser.parse_args()
    if not (ROOT / "docs" / "split-manifest.csv").exists():
        raise FileNotFoundError("Chạy python -m src.prepare_data trước.")
    from ultralytics import YOLO

    model = YOLO("yolo26n-cls.pt")
    model.train(
        data=str(PROCESSED), epochs=args.epochs, imgsz=args.imgsz,
        batch=16, workers=0, patience=5, seed=42,
        project=str(ROOT / "runs"), name="trash_cls", exist_ok=False,
    )
    run_dir = model.trainer.save_dir
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "weights" / "best.pt", MODEL)
    log = run_dir / "results.csv"
    if log.exists():
        shutil.copy2(log, ROOT / "docs" / "train-log.csv")
    print(f"Model: {MODEL}; log: {ROOT / 'docs' / 'train-log.csv'}")


if __name__ == "__main__":
    main()
