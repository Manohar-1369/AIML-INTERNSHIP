"""
YOLO11 Training Script
Trains car detection model with overfitting monitoring
"""
from ultralytics import YOLO
import os
import json
from pathlib import Path

# Configuration
DATASET_YAML = "C:/Users/manoh/OneDrive/Desktop/AIML-INTERNSHIP/week05/yolo_dataset/data.yaml"
OUTPUT_DIR = "C:/Users/manoh/OneDrive/Desktop/AIML-INTERNSHIP/week05/runs"
EPOCHS = 100  # High number to detect overfitting
IMG_SIZE = 384
BATCH_SIZE = 16

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("YOLO11 TRAINING - CAR DETECTION")
print("=" * 60)
print(f"Dataset: {DATASET_YAML}")
print(f"Epochs: {EPOCHS}")
print(f"Image Size: {IMG_SIZE}")
print(f"Batch Size: {BATCH_SIZE}")
print("=" * 60)

# Load a pretrained YOLOv11 nano model (auto-downloads if not present)
print("\n[1/3] Loading YOLOv11 model...")
model = YOLO('C:/Users/manoh/OneDrive/Desktop/AIML-INTERNSHIP/week05/yolo11n.pt')

# Train the model
print("\n[2/3] Starting training...")
print("Monitor: training loss vs validation loss")
print("Overfitting: when val_loss starts increasing after decreasing\n")

results = model.train(
    data=DATASET_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    patience=10,  # Early stopping if val loss doesn't improve for 10 epochs
    device=0,     # GPU device (0 for first GPU, use CPU if no GPU)
    project=OUTPUT_DIR,
    name='car_detection_v1',
    save=True,
    plots=True,   # Generate loss plots
    verbose=True
)

# Extract and analyze training history
print("\n[3/3] Training Complete!")
print("=" * 60)

# Find the results file
results_dir = Path(OUTPUT_DIR) / 'car_detection_v1'
results_csv = results_dir / 'results.csv'

if results_csv.exists():
    import pandas as pd
    df = pd.read_csv(results_csv)
    
    # Find epoch where validation loss started increasing
    val_loss_col = None
    for col in df.columns:
        if 'val_loss' in col.lower():
            val_loss_col = col.strip()
            break
    
    if val_loss_col:
        val_losses = df[val_loss_col].values
        
        # Find the minimum validation loss epoch
        min_epoch = val_losses.argmin()
        min_val_loss = val_losses[min_epoch]
        
        print(f"\n📊 TRAINING ANALYTICS:")
        print(f"   Best epoch (lowest val_loss): Epoch {min_epoch + 1}")
        print(f"   Best validation loss: {min_val_loss:.4f}")
        
        # Check for overfitting
        print(f"\n📈 OVERFITTING DETECTION:")
        if len(val_losses) > min_epoch + 1:
            later_loss = val_losses[-1]
            if later_loss > min_val_loss:
                epochs_after_best = len(val_losses) - min_epoch
                print(f"   ⚠️  Validation loss increased after epoch {min_epoch + 1}")
                print(f"   ⚠️  Overfitting started around epoch {min_epoch + 1}")
                print(f"   ⚠️  Consider using epoch {min_epoch + 1} weights for production")
        print()

# Save model information
print("\n📦 MODEL WEIGHTS SAVED:")
print(f"   Location: {results_dir}")
print(f"   Best weights: {results_dir}/weights/best.pt")
print(f"   Last weights: {results_dir}/weights/last.pt")
print(f"   Results CSV: {results_dir}/results.csv")
print(f"   Loss plots: {results_dir}/results.png")

print("\n" + "=" * 60)
print("✅ TRAINING COMPLETE!")
print("=" * 60)

# Create summary file
summary = {
    "dataset": DATASET_YAML,
    "epochs": EPOCHS,
    "image_size": IMG_SIZE,
    "batch_size": BATCH_SIZE,
    "model": "yolov11n",
    "results_dir": str(results_dir),
    "best_weights": str(results_dir / "weights/best.pt"),
    "last_weights": str(results_dir / "weights/last.pt")
}

with open(results_dir / "training_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n📝 Training summary saved to: training_summary.json")
