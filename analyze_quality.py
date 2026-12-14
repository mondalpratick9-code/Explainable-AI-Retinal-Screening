
import os
import csv
import numpy as np
from PIL import Image

# Project paths
csv_path = "dataset/test.csv"
image_folder = "dataset/all_images"
output_folder = "results"
output_csv = os.path.join(output_folder, "quality_report.csv")

os.makedirs(output_folder, exist_ok=True)

# Read image IDs from test.csv
image_ids = []

with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)

    for row in reader:
        image_ids.append(row["id_code"].strip().lower())

# Find images in all folders and subfolders
available_images = {}

for root, dirs, files in os.walk(image_folder):
    for filename in files:
        if filename.lower().endswith(
            (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        ):
            image_id = os.path.splitext(filename)[0].strip().lower()
            available_images[image_id] = os.path.join(root, filename)


# Calculate image quality measurements
def analyze_image(image_path):

    with Image.open(image_path) as image:
        width, height = image.size

        gray = image.convert("L")
        pixels = np.asarray(gray, dtype=np.float32)

    # 1. Brightness
    brightness = np.mean(pixels)

    # 2. Contrast
    contrast = np.std(pixels)

    # 3. Sharpness using Laplacian variance
    padded = np.pad(pixels, 1, mode="edge")

    laplacian = (
        padded[:-2, 1:-1] +
        padded[2:, 1:-1] +
        padded[1:-1, :-2] +
        padded[1:-1, 2:] -
        4 * pixels
    )

    sharpness = np.var(laplacian)

    # 4. Noise estimate (high-frequency residual)
    local_mean = (
        padded[:-2, :-2] + padded[:-2, 1:-1] +
        padded[:-2, 2:] + padded[1:-1, :-2] +
        padded[1:-1, 1:-1] + padded[1:-1, 2:] +
        padded[2:, :-2] + padded[2:, 1:-1] +
        padded[2:, 2:]
    ) / 9.0

    noise_estimate = np.std(pixels - local_mean)

    # 5. Image entropy
    histogram = np.histogram(
        pixels, bins=256, range=(0, 256)
    )[0]

    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return {
        "width": width,
        "height": height,
        "brightness": round(float(brightness), 2),
        "contrast": round(float(contrast), 2),
        "sharpness": round(float(sharpness), 2),
        "noise_estimate": round(float(noise_estimate), 2),
        "entropy": round(float(entropy), 2)
    }


# Analyse all matching images
results = []
failed = []

for index, image_id in enumerate(image_ids, start=1):

    if image_id not in available_images:
        continue

    image_path = available_images[image_id]

    try:
        measurements = analyze_image(image_path)

        results.append({
            "image_id": image_id,
            **measurements
        })

    except Exception as error:
        failed.append((image_id, str(error)))

    if index % 100 == 0:
        print("Checked", index, "CSV entries")


# Save measurements in CSV
if results:
    fieldnames = results[0].keys()

    with open(output_csv, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


# Display summary
print("\nIMAGE QUALITY ANALYSIS COMPLETED")
print("--------------------------------")
print("CSV IDs:", len(image_ids))
print("Images analysed:", len(results))
print("Missing images:", len(image_ids) - len(available_images))
print("Failed images:", len(failed))
print("Report saved at:", output_csv)

if failed:
    print("\nFirst 5 failed images:")
    for item in failed[:5]:
        print(item)
