import subprocess
from pathlib import Path

from ultralytics import YOLO


INPUT_DIR = Path(r"c:\Users\manoh\OneDrive\Desktop\AIML-INTERNSHIP\week01\Task02")
OUTPUT_DIR = Path(r"c:\Users\manoh\OneDrive\Desktop\AIML-INTERNSHIP\week02\annotated_frames")
OUTPUT_VIDEO = Path(r"c:\Users\manoh\OneDrive\Desktop\AIML-INTERNSHIP\week02\detected_video.mp4")
MUSIC_PATH = Path(r"c:\Users\manoh\OneDrive\Desktop\AIML-INTERNSHIP\week01\Task03\music.mp3")
FINAL_VIDEO_WITH_AUDIO = Path(r"c:\Users\manoh\OneDrive\Desktop\AIML-INTERNSHIP\week02\detected_video_with_music.mp4")
MODEL_PATH = Path(r"c:\Users\manoh\OneDrive\Desktop\AIML-INTERNSHIP\week02\yolo11n.pt")


def save_ppm(image_array, output_path: Path) -> None:
    rgb_image = image_array[:, :, ::-1]
    height, width = rgb_image.shape[:2]
    with output_path.open("wb") as file_handle:
        file_handle.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        file_handle.write(rgb_image.tobytes())


def main() -> None:
    model = YOLO(str(MODEL_PATH))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        [*INPUT_DIR.glob("*.jpg"), *INPUT_DIR.glob("*.jpeg"), *INPUT_DIR.glob("*.png")]
    )

    if not image_paths:
        raise FileNotFoundError(f"No images found in {INPUT_DIR}")

    for index, image_path in enumerate(image_paths, start=1):
        results = model.predict(source=str(image_path), save=False, verbose=False)
        annotated_frame = results[0].plot()

        output_image_path = OUTPUT_DIR / f"frame_{index:04d}.ppm"
        save_ppm(annotated_frame, output_image_path)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            "30",
            "-i",
            str(OUTPUT_DIR / "frame_%04d.ppm"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(OUTPUT_VIDEO),
        ],
        check=True,
    )

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(OUTPUT_VIDEO),
            "-i",
            str(MUSIC_PATH),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(FINAL_VIDEO_WITH_AUDIO),
        ],
        check=True,
    )

    print(f"Annotated images saved to: {OUTPUT_DIR}")
    print(f"Video saved to: {OUTPUT_VIDEO}")
    print(f"Video with music saved to: {FINAL_VIDEO_WITH_AUDIO}")


if __name__ == "__main__":
    main()