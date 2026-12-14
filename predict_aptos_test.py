
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array
from tqdm import tqdm

# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODEL_PATH = "results/fine_tuned_mobilenetv2.keras"

IMAGE_FOLDER = (
    r"C:\Users\monda\Downloads"
    r"\test_images-20261213T174716Z-1-001\test_images"
)

CSV_PATH = "dataset/test.csv"

OUTPUT_FOLDER = "results"
OUTPUT_CSV = os.path.join(
    OUTPUT_FOLDER,
    "aptos_test_predictions.csv"
)

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("\nLoading fine-tuned MobileNetV2 model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!")

# --------------------------------------------------
# LOAD TEST IMAGE IDS
# --------------------------------------------------

test_data = pd.read_csv(CSV_PATH)

image_ids = test_data["id_code"].astype(str).tolist()

print("Total test image IDs:", len(image_ids))

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(img_path):

    img = load_img(
        img_path,
        target_size=IMAGE_SIZE
    )

    img_array = img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    # Model already contains an internal Rescaling layer.
# Keep image pixels in the 0-255 range.

    return img_array

# --------------------------------------------------
# GENERATE PREDICTIONS
# --------------------------------------------------

results = []

print("\nGenerating predictions...")

for start in tqdm(
    range(0, len(image_ids), BATCH_SIZE)
):

    batch_ids = image_ids[
        start:start + BATCH_SIZE
    ]

    batch_images = []

    for image_id in batch_ids:

        img_path = os.path.join(
            IMAGE_FOLDER,
            image_id + ".png"
        )

        if not os.path.exists(img_path):
            raise FileNotFoundError(
                f"Image not found: {img_path}"
            )

        batch_images.append(
            preprocess_image(img_path)[0]
        )

    batch_array = np.array(batch_images)

    predictions = model.predict(
        batch_array,
        verbose=0
    )

    predicted_grades = np.argmax(
        predictions,
        axis=1
    )

    confidence_scores = np.max(
        predictions,
        axis=1
    )

    for i, image_id in enumerate(batch_ids):

        results.append({

            "Image ID": image_id,

            "Predicted Grade": int(
                predicted_grades[i]
            ),

            "Prediction Confidence (%)": round(
                float(confidence_scores[i]) * 100,
                2
            )

        })

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_CSV,
    index=False
)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n----------------------------------")
print("APTOS TEST PREDICTIONS COMPLETED")
print("----------------------------------")

print("Total images processed:", len(results_df))

print("\nPredicted grade distribution:")

print(
    results_df["Predicted Grade"]
    .value_counts()
    .sort_index()
)

print("\nPrediction file saved at:")

print(OUTPUT_CSV)

print("\nNOTE:")
print(
    "These are model predictions, not verified "
    "accuracy results. Ground-truth labels are unavailable."
)
