
import os
import csv
import numpy as np
from PIL import Image, ImageFilter

csv_path = "dataset/train.csv"
image_folder = "dataset/train_images"
output_file = "results/training_quality_report.csv"

os.makedirs("results", exist_ok=True)

# Read labelled image IDs
with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

labelled_ids = {
    row["id_code"].strip().lower(): row["diagnosis"]
    for row in rows
}

results = []
failed = 0
processed = 0

print("Starting training image analysis...", flush=True)

for root, dirs, files in os.walk(image_folder):
    for filename in files:

        image_id = os.path.splitext(filename)[0].strip().lower()

        if image_id not in labelled_ids:
            continue

        image_path = os.path.join(root, filename)

        try:
            with Image.open(image_path) as original:
                image = original.convert("L")
                array = np.array(image, dtype=np.float32)

                brightness = np.mean(array)
                contrast = np.std(array)

                edges = image.filter(ImageFilter.FIND_EDGES)
                sharpness = np.var(np.array(edges, dtype=np.float32))

                blurred = image.filter(ImageFilter.GaussianBlur(radius=1))
                blurred_array = np.array(blurred, dtype=np.float32)
                noise = np.mean(np.abs(array - blurred_array))

                histogram = image.histogram()
                probabilities = np.array(histogram, dtype=np.float64)
                probabilities /= probabilities.sum()
                probabilities = probabilities[probabilities > 0]
                entropy = -np.sum(probabilities * np.log2(probabilities))

                results.append([
                    image_id,
                    labelled_ids[image_id],
                    image.width,
                    image.height,
                    round(brightness, 2),
                    round(contrast, 2),
                    round(sharpness, 2),
                    round(noise, 2),
                    round(entropy, 2)
                ])

            processed += 1

            if processed % 100 == 0:
                print("Processed:", processed, "/", len(labelled_ids), flush=True)

        except Exception as error:
            failed += 1
            print("Error:", filename, error, flush=True)

processed_ids = {row[0] for row in results}
missing = len(set(labelled_ids.keys()) - processed_ids)

with open(output_file, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "id_code", "diagnosis", "width", "height",
        "brightness", "contrast", "sharpness", "noise", "entropy"
    ])
    writer.writerows(results)

print("\nTRAINING IMAGE QUALITY ANALYSIS")
print("--------------------------------")
print("Labelled images in CSV:", len(labelled_ids))
print("Images analysed:", len(results))
print("Missing images:", missing)
print("Failed images:", failed)
print("Report saved at:", output_file)


