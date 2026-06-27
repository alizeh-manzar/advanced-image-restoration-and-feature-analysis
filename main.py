import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from skimage import exposure
from tqdm import tqdm
import shutil

# ---------- CONFIG ----------
DATASET_DIR = "sub_dataset"
OUTPUT_DIR = "processed_dataset"
IMG_SIZE = (224, 224)

# ---------- PREPROCESSING FUNCTION ----------
def preprocess_image(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None

    # Resize
    img_resized = cv2.resize(img, IMG_SIZE)

    # CLAHE for contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_clahe = clahe.apply(img_resized)

    # Normalize to [0,1]
    img_norm = img_clahe / 255.0

    # Convert to RGB
    img_rgb = cv2.cvtColor((img_norm * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return img_rgb


# ---------- LOAD ALL IMAGES (INCLUDING SUBFOLDERS) ----------
def load_all_image_paths(root_dir):
    img_paths = []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_paths.append(os.path.join(root, f))
    return img_paths


# ---------- SAVE IMAGE TO NEW FOLDER ----------
def save_image(img, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, (img * 255).astype(np.uint8))


# ---------- MAIN PIPELINE ----------
if __name__ == "__main__":
    print("🔍 Scanning dataset...")
    all_image_paths = load_all_image_paths(DATASET_DIR)
    print(f"Found {len(all_image_paths)} images total.")

    # Preprocess all images
    processed_images = []
    valid_paths = []

    for path in tqdm(all_image_paths, desc="Processing images"):
        img = preprocess_image(path)
        if img is not None:
            processed_images.append(img)
            valid_paths.append(path)

    print(f"✅ Processed {len(processed_images)} images successfully.")

    # ---------- SPLIT DATA ----------
    print("Splitting dataset into Train / Validation / Test...")
    train_paths, temp_paths = train_test_split(valid_paths, test_size=0.3, random_state=42)
    val_paths, test_paths = train_test_split(temp_paths, test_size=0.5, random_state=42)

    print(f"Train: {len(train_paths)}, Validation: {len(val_paths)}, Test: {len(test_paths)}")

    # ---------- SAVE SPLITS ----------
    print("Saving preprocessed images...")

    for path in tqdm(train_paths, desc="Saving Train"):
        img = preprocess_image(path)
        rel_path = os.path.relpath(path, DATASET_DIR)
        save_image(img, os.path.join(OUTPUT_DIR, "train", rel_path))

    for path in tqdm(val_paths, desc="Saving Validation"):
        img = preprocess_image(path)
        rel_path = os.path.relpath(path, DATASET_DIR)
        save_image(img, os.path.join(OUTPUT_DIR, "val", rel_path))

    for path in tqdm(test_paths, desc="Saving Test"):
        img = preprocess_image(path)
        rel_path = os.path.relpath(path, DATASET_DIR)
        save_image(img, os.path.join(OUTPUT_DIR, "test", rel_path))

    print("\n✅ All images processed and saved successfully!")
    print(f"Output structure created at: {OUTPUT_DIR}")
