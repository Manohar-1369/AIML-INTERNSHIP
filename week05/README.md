# 🚗 Automated Vehicle Detection System

A computer vision project demonstrating real-time vehicle detection using YOLOv11 (Ultralytics) trained on custom datasets.

## Project Overview

This project detects and localizes vehicles in video frames with high precision, achieving:
- **72.8% mAP50** (Average Precision at IoU=0.50)
- **100% Precision** (zero false positives)
- **72.2% Recall** (detects most vehicles)
- **~21ms inference per frame** on CPU

## Dataset

- **Total Frames:** 36 images
- **Training Set:** 29 images
- **Validation Set:** 7 images
- **Input Resolution:** 384×682px
- **Format:** YOLO normalized bounding box format (class_id center_x center_y width height)
- **Classes:** 1 class (car detection)

## Model Details

- **Architecture:** YOLOv11 Nano (Ultralytics)
- **Training Duration:** 100 epochs
- **Batch Size:** 4 (CPU optimization)
- **Device:** Intel Core i7-13620H (CPU-only, no GPU)
- **Training Time:** ~18 minutes
- **Framework:** PyTorch 2.11.0 + CPU

## Project Structure

```
week05/
├── outputs_final/
│   ├── car_detection_demo_WITH_BOXES.mp4    # 9-second video with detections
│   ├── car_detection_composite_WITH_BOXES.jpg  # Stacked 36-frame composite
│   └── SOCIAL_MEDIA_POST_FINAL.txt          # LinkedIn/social media post
├── yolo_dataset/                            # YOLO format dataset
│   ├── data.yaml                            # Dataset config
│   ├── images/
│   │   ├── train/  (29 images)
│   │   └── val/    (7 images)
│   └── labels/
│       ├── train/  (29 annotation files)
│       └── val/    (7 annotation files)
├── test_all/                                # 36 test frames for inference
├── create_outputs_final.py                  # Final output generation script
├── predict_all.py                           # Inference on all 36 frames
├── train.py                                 # Training script
├── resize_images.py                         # Image preprocessing
├── prepare_all_frames.py                    # Dataset preparation
└── README.md                                # This file
```

## Files in This Repository

### Code
- **create_outputs_final.py** - Generates video, composite image, and social media post from predictions
- **predict_all.py** - Runs inference on all test frames using trained model
- **train.py** - Training script configuration
- **resize_images.py** - Resizes images to 384×682px
- **prepare_all_frames.py** - Copies test frames from week04

### Outputs
- **car_detection_demo_WITH_BOXES.mp4** - 9-second video (36 frames @ 4fps) with bounding boxes
- **car_detection_composite_WITH_BOXES.jpg** - Vertical stack of all 36 frames (720×46,080px)
- **SOCIAL_MEDIA_POST_FINAL.txt** - Ready-to-post LinkedIn/social media content

### Data
- **yolo_dataset/** - Full training and validation dataset in YOLO format
- **test_all/** - 36 test frames for inference evaluation

## Model Download

The trained model is stored separately due to size constraints. To obtain the trained weights:
- Contact the repository maintainer
- Download from the project's release page
- Path: `runs/detect/runs/car_detection_v2-2/weights/best.pt`

## Usage

### 1. Install Dependencies
```bash
pip install ultralytics pillow imageio imageio-ffmpeg torch
```

### 2. Run Inference on Test Images
```bash
python predict_all.py
```
This generates predictions with bounding boxes saved to `runs/runs/detect/predictions/car_detection_all_36_TRAINED/`

### 3. Generate Outputs (Video + Composite + Social Post)
```bash
python create_outputs_final.py
```
Output files are created in `outputs_final/`:
- `car_detection_demo_WITH_BOXES.mp4`
- `car_detection_composite_WITH_BOXES.jpg`
- `SOCIAL_MEDIA_POST_FINAL.txt`

### 4. Train Custom Model
```bash
python train.py
```
Modify `train.py` to adjust hyperparameters (epochs, batch size, learning rate, etc.)

## Performance Metrics

**Training Results (100 epochs):**
- Precision: 100%
- Recall: 72.2%
- mAP50: 0.728
- mAP50-95: 0.519

**Inference Speed:**
- Preprocess: 0.9ms per image
- Inference: 21.0ms per image
- Postprocess: 1.0ms per image

## Key Findings

1. **Early stopping was problematic** - Initial training with patience=10 caused the model to stop at epoch 13 with 0% detection capability
2. **Full training improved results** - Training for 100 epochs without early stopping achieved 72.8% mAP
3. **CPU training is feasible** - Although slower (~18 min), CPU-only training works well for small datasets
4. **Small dataset considerations** - 36 images (29 train, 7 val) is minimal but sufficient for proof-of-concept

## Technical Stack

- **Object Detection:** Ultralytics YOLOv11 Nano
- **Deep Learning:** PyTorch 2.11.0 + CPU
- **Image Processing:** Pillow (PIL) 12.1.0
- **Video Generation:** imageio 2.37.3 + imageio-ffmpeg 0.6.0
- **Framework:** Python 3.11+

## Social Media

Check `outputs_final/SOCIAL_MEDIA_POST_FINAL.txt` for a ready-to-post description on LinkedIn, Twitter, and other platforms.

## License

[Your license here]

## Contact & Attribution

**Project by:** Mano H  
**Institution:** IIITH (International Institute of Information Technology, Hyderabad)  
**Program:** AI/ML Internship - Week 05

---

**Last Updated:** May 11, 2026
