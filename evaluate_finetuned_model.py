
import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score
)

# ----------------------------------
# 1. File locations
# ----------------------------------

model_path = Path("results/fine_tuned_mobilenetv2.keras")
csv_path = Path("dataset_split/validation_data.csv")

output_folder = Path("results/fine_tuned_evaluation")
output_folder.mkdir(parents=True, exist_ok=True)

# ----------------------------------
# 2. Load model and validation data
# ----------------------------------

print("Loading fine-tuned model...")

model = tf.keras.models.load_model(model_path)

df = pd.read_csv(csv_path)

print("Validation images:", len(df))

# ----------------------------------
# 3. Load validation images
# ----------------------------------

images = []
actual_labels = []
image_names = []

print("\nLoading images...")

for _, row in df.iterrows():

    image_path = Path(str(row["processed_path"]))

    if not image_path.is_absolute():
        image_path = Path.cwd() / image_path

    if not image_path.exists():
        print("Missing image:", image_path)
        continue

    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))

    # Keep pixel values between 0 and 255.
    # The model already contains a rescaling layer.
    image_array = np.array(image, dtype=np.float32)

    images.append(image_array)
    actual_labels.append(int(row["diagnosis"]))
    image_names.append(row["id_code"])

X = np.array(images, dtype=np.float32)
y_true = np.array(actual_labels)

print("Successfully loaded:", len(X))

# ----------------------------------
# 4. Predict using fine-tuned model
# ----------------------------------

print("\nPredicting validation images...")

probabilities = model.predict(X, batch_size=16, verbose=1)

y_pred = np.argmax(probabilities, axis=1)

confidence = np.max(probabilities, axis=1)

# ----------------------------------
# 5. Calculate evaluation metrics
# ----------------------------------

accuracy = accuracy_score(y_true, y_pred)

qwk = cohen_kappa_score(
    y_true,
    y_pred,
    weights="quadratic"
)

print("\nFINE-TUNED MODEL RESULTS")
print("--------------------------------")

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Quadratic Weighted Kappa: {qwk:.4f}")

# ----------------------------------
# 6. Classification report
# ----------------------------------

grade_names = [
    "Grade 0",
    "Grade 1",
    "Grade 2",
    "Grade 3",
    "Grade 4"
]

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4],
    target_names=grade_names,
    zero_division=0,
    output_dict=True
)

report_df = pd.DataFrame(report).transpose()

print("\nCLASSIFICATION REPORT")
print("--------------------------------")
print(report_df.round(3))

report_df.to_csv(
    output_folder / "classification_report.csv"
)

# ----------------------------------
# 7. Confusion matrix
# ----------------------------------

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3, 4]
)

cm_df = pd.DataFrame(
    cm,
    index=grade_names,
    columns=grade_names
)

print("\nCONFUSION MATRIX")
print("--------------------------------")
print(cm_df)

cm_df.to_csv(
    output_folder / "confusion_matrix.csv"
)

# ----------------------------------
# 8. Save individual predictions
# ----------------------------------

prediction_df = pd.DataFrame({
    "image_name": image_names,
    "actual_grade": y_true,
    "predicted_grade": y_pred,
    "confidence": confidence
})

prediction_df.to_csv(
    output_folder / "validation_predictions.csv",
    index=False
)

# ----------------------------------
# 9. Final message
# ----------------------------------

print("\nEVALUATION COMPLETED")
print("--------------------------------")
print("Results saved inside:", output_folder)
