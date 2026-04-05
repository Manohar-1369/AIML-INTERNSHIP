from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model("image.jpg", save=True)

print("All detections completed!")