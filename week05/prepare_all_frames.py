from pathlib import Path
import shutil

# Copy all 36 frames from week04/Task02
src_dir = Path('../week04/Task02/extracted_frames')
dst_dir = Path('test_all')
dst_dir.mkdir(exist_ok=True)

# Clear old test_all folder
for f in dst_dir.glob('*'):
    if f.is_file():
        f.unlink()

# Copy all frames
if src_dir.exists():
    for frame in sorted(src_dir.glob('*.jpg')):
        shutil.copy(frame, dst_dir / frame.name)
    frame_count = len(list(dst_dir.glob('*.jpg')))
    print(f'✓ Copied {frame_count} frames to test_all')
else:
    print(f'Source directory not found: {src_dir}')
