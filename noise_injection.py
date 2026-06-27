import os
import cv2
import numpy as np
from skimage.util import random_noise
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# ==== PATHS ====
INPUT_FOLDER = "sub_dataset"         # where your original images are stored
OUTPUT_FOLDER = "noisy_dataset"      # noisy images will be saved here
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ==== HELPER: Load all image file paths ====
def load_image_paths(folder):
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']
    return [os.path.join(folder, f) for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in valid_exts]

# ==== HELPER: Read & convert to grayscale (optional, for X-ray) ====
def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)  # X-ray is usually grayscale
    img = img.astype(np.float32) / 255.0          # normalize between 0–1
    return img

# ==== NOISE FUNCTIONS ====
def add_gaussian_noise(image, var):
    return random_noise(image, mode='gaussian', var=var)

def add_salt_pepper_noise(image, amount):
    return random_noise(image, mode='s&p', amount=amount)

def add_speckle_noise(image, var):
    return random_noise(image, mode='speckle', var=var)

def add_poisson_noise(image):
    return random_noise(image, mode='poisson')

# ==== PARAMETER SWEEPS ====
gaussian_vars = [0.005, 0.01, 0.02]
sp_amounts = [0.01, 0.03, 0.05]
speckle_vars = [0.005, 0.01, 0.02]
poisson_params = [None]  # no parameter needed

# ==== METRICS STORAGE ====
results = []

# ==== PROCESS IMAGES ====
image_paths = load_image_paths(INPUT_FOLDER)
print(f"Found {len(image_paths)} images in {INPUT_FOLDER}")

for img_path in tqdm(image_paths, desc="Processing images"):
    img_name = os.path.basename(img_path)
    clean_img = read_image(img_path)

    # --- Gaussian Noise ---
    for v in gaussian_vars:
        noisy_img = add_gaussian_noise(clean_img, var=v)
        noisy_uint8 = (noisy_img * 255).astype(np.uint8)
        psnr_val = psnr(clean_img, noisy_img)
        ssim_val = ssim(clean_img, noisy_img, data_range=1.0)
        save_dir = os.path.join(OUTPUT_FOLDER, f"gaussian_var_{v}")
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(save_dir, img_name), noisy_uint8)
        results.append(["Gaussian", v, psnr_val, ssim_val])

    # --- Salt & Pepper Noise ---
    for amt in sp_amounts:
        noisy_img = add_salt_pepper_noise(clean_img, amount=amt)
        noisy_uint8 = (noisy_img * 255).astype(np.uint8)
        psnr_val = psnr(clean_img, noisy_img)
        ssim_val = ssim(clean_img, noisy_img, data_range=1.0)
        save_dir = os.path.join(OUTPUT_FOLDER, f"sp_amount_{amt}")
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(save_dir, img_name), noisy_uint8)
        results.append(["Salt&Pepper", amt, psnr_val, ssim_val])

    # --- Speckle Noise ---
    for v in speckle_vars:
        noisy_img = add_speckle_noise(clean_img, var=v)
        noisy_uint8 = (noisy_img * 255).astype(np.uint8)
        psnr_val = psnr(clean_img, noisy_img)
        ssim_val = ssim(clean_img, noisy_img, data_range=1.0)
        save_dir = os.path.join(OUTPUT_FOLDER, f"speckle_var_{v}")
        os.makedirs(save_dir, exist_ok=True)
        cv2.imwrite(os.path.join(save_dir, img_name), noisy_uint8)
        results.append(["Speckle", v, psnr_val, ssim_val])

    # --- Poisson Noise ---
    noisy_img = add_poisson_noise(clean_img)
    noisy_uint8 = (noisy_img * 255).astype(np.uint8)
    psnr_val = psnr(clean_img, noisy_img)
    ssim_val = ssim(clean_img, noisy_img, data_range=1.0)
    save_dir = os.path.join(OUTPUT_FOLDER, f"poisson")
    os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(os.path.join(save_dir, img_name), noisy_uint8)
    results.append(["Poisson", "-", psnr_val, ssim_val])

# ==== SAVE METRICS TO CSV ====
import csv
with open("noise_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Noise_Type", "Parameter", "PSNR", "SSIM"])
    writer.writerows(results)

print("✅ Noise injection completed.")
print("📊 Metrics saved in noise_metrics.csv")
print("🖼️ Noisy images saved in noisy_dataset/")
