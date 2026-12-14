
import os
import csv
from PIL import Image

# Input and output folders
input_folder = "processed_dataset/acceptable"
output_folder = "processed_dataset/preprocessed"

# Create output folder if it does not exist
os.makedirs(output_folder, exist_ok=True)

# Target image size
target_size = (224, 224)

processed = 0
failed = 0

# Store preprocessing details
report = []

for filename in os.listdir(input_folder):

    if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):

        input_path = os.path.join(input_folder, filename)

        try:
            with Image.open(input_path) as image:

                original_width, original_height = image.size

                # Convert image to RGB
                image = image.convert("RGB")

                # Resize image
                image = image.resize(
                    target_size,
                    Image.Resampling.LANCZOS
                )

                # Save processed image
                output_path = os.path.join(
                    output_folder,
                    os.path.splitext(filename)[0] + ".png"
                )

                image.save(output_path)

                processed += 1

                report.append([
                    filename,
                    original_width,
                    original_height,
                    target_size[0],
                    target_size[1],
                    "Success"
                ])

        except Exception as error:
            failed += 1
            print("Error processing", filename, ":", error)

# Save preprocessing report
with open("results/preprocessing_report.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Image ID",
        "Original Width",
        "Original Height",
        "Processed Width",
        "Processed Height",
        "Status"
    ])

    writer.writerows(report)

print("\nIMAGE PREPROCESSING COMPLETED")
print("--------------------------------")
print("Images successfully processed:", processed)
print("Failed images:", failed)
print("Target image size: 224 x 224")
print("Output folder:", output_folder)
print("Report saved: results/preprocessing_report.csv")
