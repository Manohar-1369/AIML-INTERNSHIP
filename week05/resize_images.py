from PIL import Image
import os
from pathlib import Path

def resize_images(input_dir, output_dir, target_width=384):
    """
    Resize all images in input_dir to target_width while maintaining aspect ratio.
    Saves resized images to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.ppm')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)
            
            try:
                # Open image
                img = Image.open(input_path)
                
                # Calculate new height maintaining aspect ratio
                aspect_ratio = img.height / img.width
                new_height = int(target_width * aspect_ratio)
                
                # Resize image
                resized_img = img.resize((target_width, new_height), Image.Resampling.LANCZOS)
                
                # Save resized image (convert to jpg if needed)
                if filename.lower().endswith('.ppm'):
                    output_path = output_path.replace('.ppm', '.jpg')
                
                resized_img.save(output_path, quality=95)
                print(f"✓ Resized: {filename} -> {target_width}x{new_height}")
            except Exception as e:
                print(f"✗ Error processing {filename}: {e}")

# Resize training images
print("Resizing training images...")
resize_images(
    'C:\\Users\\manoh\\OneDrive\\Desktop\\AIML-INTERNSHIP\\week05\\task01\\yolo_dataset\\images\\train',
    'C:\\Users\\manoh\\OneDrive\\Desktop\\AIML-INTERNSHIP\\week05\\task01\\yolo_dataset\\images\\train',
    target_width=384
)

# Resize validation images
print("\nResizing validation images...")
resize_images(
    'C:\\Users\\manoh\\OneDrive\\Desktop\\AIML-INTERNSHIP\\week05\\task01\\yolo_dataset\\images\\val',
    'C:\\Users\\manoh\\OneDrive\\Desktop\\AIML-INTERNSHIP\\week05\\task01\\yolo_dataset\\images\\val',
    target_width=384
)

print("\n✓ All images resized successfully!")
print("✓ Label files remain unchanged (normalized coordinates preserve validity)")
