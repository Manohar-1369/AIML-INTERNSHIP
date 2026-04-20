"""Week 03 - YOLO training script.

This script trains Ultralytics YOLO on a small dataset for 5 epochs.
Run inside your virtual environment.
"""

from ultralytics import YOLO


def main() -> None:
    """Train YOLO11n on coco8 and print a completion message."""
    model = YOLO("yolo11n.pt")

    # Default outputs go to runs/detect/train (or train2, train3, ...).
    train_results = model.train(data="coco8.yaml", epochs=5)

    save_dir = getattr(train_results, "save_dir", "runs/detect/train")
    print("Training completed successfully.")
    print(f"Results saved in: {save_dir}")


if __name__ == "__main__":
    main()
