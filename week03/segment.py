"""Week 03 - YOLO semantic segmentation script.

This script performs segmentation on all images in week03/images
and saves outputs in week03/seg_output/results.

Tip:
- If your source images are .ppm, they are auto-converted to .png because
  Ultralytics predict expects formats like jpg/png.
"""

import os
from pathlib import Path

import cv2
from ultralytics import YOLO


VALID_INPUT_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".ppm"}


def _prepare_images(images_dir: Path) -> tuple[list[Path], int]:
    """Collect valid images and convert .ppm files to .png for YOLO predict."""
    all_files = sorted([p for p in images_dir.iterdir() if p.is_file()])
    image_files = [p for p in all_files if p.suffix.lower() in VALID_INPUT_EXTENSIONS]

    converted_count = 0
    prepared_files: list[Path] = []
    for image_path in image_files:
        if image_path.suffix.lower() == ".ppm":
            png_path = image_path.with_suffix(".png")
            if not png_path.exists():
                frame = cv2.imread(str(image_path))
                if frame is not None:
                    cv2.imwrite(str(png_path), frame)
                    converted_count += 1
            if png_path.exists():
                prepared_files.append(png_path)
            continue

        prepared_files.append(image_path)

    return sorted(prepared_files), converted_count


def main() -> None:
    """Run segmentation on every image in the images folder."""
    base_dir = Path(__file__).resolve().parent
    images_dir = base_dir / "images"
    output_project = base_dir / "seg_output"
    output_results = output_project / "results"

    # Ensure expected folders exist.
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(output_results, exist_ok=True)

    prepared_files, converted_count = _prepare_images(images_dir)
    if not prepared_files:
        print(f"No supported images found in: {images_dir}")
        print("Add images first, then run this script again.")
        return

    if converted_count:
        print(f"Converted {converted_count} .ppm files to .png for segmentation.")

    model = YOLO("yolo11n-seg.pt")

    # Higher imgsz and retina masks usually produce cleaner mask boundaries.
    model.predict(
        source=str(images_dir),
        save=True,
        project=str(output_project),
        name="results",
        exist_ok=True,
        imgsz=960,
        retina_masks=True,
        conf=0.25,
    )

    print("Segmentation completed successfully.")
    print(f"Segmented outputs saved in: {output_results}")


if __name__ == "__main__":
    main()
