"""Week 03 - Build a video from segmented images.

Reads images from week03/seg_output/results and creates seg_video.mp4.
You can tune FPS with environment variable SEG_VIDEO_FPS (default: 30).
"""

import os
import re
import subprocess

import cv2


VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def natural_sort_key(filename: str):
    """Sort text with numbers in human order (img2 before img10)."""
    parts = re.split(r"(\d+)", filename)
    return [int(part) if part.isdigit() else part.lower() for part in parts]


def try_merge_audio(video_path: str, audio_path: str, output_path: str) -> None:
    """Optionally merge audio with ffmpeg if the audio file exists."""
    if not os.path.exists(audio_path):
        print(f"Audio not found, skipping merge: {audio_path}")
        return

    command = [
        "ffmpeg",
        "-y",
        "-i",
        video_path,
        "-i",
        audio_path,
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-shortest",
        output_path,
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        print(f"Video with music saved: {output_path}")
    except FileNotFoundError:
        print("FFmpeg not found in PATH. Install FFmpeg to enable audio merge.")
    except subprocess.CalledProcessError as error:
        print("FFmpeg merge failed.")
        print(error.stderr)


def main() -> None:
    """Convert segmented output images into an MP4 video."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(base_dir, "seg_output", "results")
    output_video = os.path.join(base_dir, "seg_video.mp4")
    output_video_with_audio = os.path.join(base_dir, "seg_video_with_audio.mp4")
    music_dir = os.path.join(base_dir, "music")
    music_file = os.path.join(music_dir, "background_music.mp3")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(music_dir, exist_ok=True)

    image_files = [
        name for name in os.listdir(input_dir) if name.lower().endswith(VALID_EXTENSIONS)
    ]
    image_files = sorted(image_files, key=natural_sort_key)

    if not image_files:
        print(f"No images found in: {input_dir}")
        print("Run segment.py first and ensure outputs exist.")
        return

    first_image_path = os.path.join(input_dir, image_files[0])
    first_frame = cv2.imread(first_image_path)

    if first_frame is None:
        print(f"Could not read first image: {first_image_path}")
        return

    height, width = first_frame.shape[:2]
    fps = float(os.environ.get("SEG_VIDEO_FPS", "30"))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    for image_name in image_files:
        image_path = os.path.join(input_dir, image_name)
        frame = cv2.imread(image_path)

        if frame is None:
            print(f"Skipping unreadable image: {image_path}")
            continue

        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        writer.write(frame)

    writer.release()
    print("Video created successfully.")
    print(f"Saved video: {output_video}")
    print(f"FPS used: {fps}")

    # Optional: add music using FFmpeg via Python subprocess.
    try_merge_audio(output_video, music_file, output_video_with_audio)

    # Equivalent direct command:
    # ffmpeg -i seg_video.mp4 -i music/background_music.mp3 -c:v copy -c:a aac -shortest seg_video_with_audio.mp4


if __name__ == "__main__":
    main()
