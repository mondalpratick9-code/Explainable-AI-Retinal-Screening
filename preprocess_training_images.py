
import os
import csv
from PIL import Image, ImageOps

csv_path = "dataset/train.csv"
image_folder = "dataset/train_images"
output_folder = "processed_dataset/training_images"
report_path = "results/training_preprocessing_report.csv"

os.makedirs(output_folder, exist_ok=True)
os.makedirs("results", exist_ok=True)

# Read image IDs and diagnosis labels
with open(csv_path, "r", encoding="utf-8-sig", newline="") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

labels = {
    row["id_code"].strip().lower(): row["diagnosis"]
    for row in rows
}

processed = []
failed = 0
found_ids = set()

print("Starting training image preprocessing...", flush=True)

# Search all ZIP-part folders
for root, dirs, files in os.walk(image_folder):
    for filename in files:

        image_id = os.path.splitext(filename)[0].strip().lower()

        if image_id not in labels or image_id in found_ids:
            continue

        image_path = os.path.join(root, filename)

        try:
            with Image.open(image_path) as original:
                original_width, original_height = original.size

                image = original.convert("RGB")

                # Resize while preserving aspect ratio.
                # Black padding makes the final image 224 x 224.
                image = ImageOps.pad(
                    image,
                    (224, 224),
                    method=Image.Resampling.LANCZOS,
                    color=(0, 0, 0),
                    centering=(0.5, 0.5)
                )

                output_path = os.path.join(
                    output_folder, image_id + ".png"
                )

                image.save(output_path, format="PNG")

            processed.append([
                image_id,
                labels[image_id],
                original_width,
                original_height,
                224,
                224,
                output_path
            ])

            found_ids.add(image_id)

            if len(processed) % 100 == 0:
                print(
                    "Processed:", len(processed), "/", len(labels),
                    flush=True
                )

        except Exception as error:
            failed += 1
            print("Error:", filename, error, flush=True)

missing = len(set(labels.keys()) - found_ids)

# Save preprocessing report
with open(report_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "id_code",
        "diagnosis",
        "original_width",
        "original_height",
        "processed_width",
        "processed_height",
        "processed_path"
    ])

    writer.writerows(processed)

print("\nTRAINING IMAGE PREPROCESSING")
print("--------------------------------")
print("Total labelled images:", len(labels))
print("Successfully processed:", len(processed))
print("Missing images:", missing)
print("Failed images:", failed)
print("Output folder:", output_folder)
print("Report saved at:", report_path)
