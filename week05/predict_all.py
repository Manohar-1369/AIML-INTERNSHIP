"""
Run inference on all 36 test frames using the trained model
"""
from pathlib import Path
from ultralytics import YOLO

test_folder = Path('test_all')
model_path = Path('runs/car_detection_v1/weights/best.pt')

print(f"Loading model: {model_path}")
model = YOLO(str(model_path))

print(f"\nRunning prediction on {len(list(test_folder.glob('*.jpg')))} test images...")
results = model.predict(
    source=str(test_folder), 
    save=True,
    project=str(Path('predictions')),
    name='car_detection_all_36_low_conf',
    conf=0.1  # Lower confidence to catch more detections
)

print(f"\nResults saved to {Path('predictions/car_detection_all_36').resolve()}")
print("Prediction complete.")
