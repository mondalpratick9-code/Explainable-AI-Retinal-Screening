
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score
)

# ---------------------------------
# 1. LOAD VALIDATION DATA
# ---------------------------------

val_df = pd.read_csv(
    "dataset_split/validation_data.csv"
)

paths = val_df["processed_path"].astype(str).values
true_labels = val_df["diagnosis"].astype(int).values

# ---------------------------------
# 2. LOAD TRAINED MODEL
# ---------------------------------

model = tf.keras.models.load_model(
    "results/fine_tuned_mobilenetv2.keras"
)
print("\nLOADED MODEL SUMMARY")
model.summary()

print("Model loaded successfully!")

# ---------------------------------
# 3. LOAD VALIDATION IMAGES
# ---------------------------------

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_png(
        image,
        channels=3
    )

    image = tf.ensure_shape(
        image,
        [224, 224, 3]
    )

    image = tf.cast(image, tf.float32)

    return image, label


dataset = tf.data.Dataset.from_tensor_slices(
    (paths, true_labels)
)

dataset = dataset.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

dataset = dataset.batch(16).prefetch(
    tf.data.AUTOTUNE
)

# ---------------------------------
# 4. GENERATE PREDICTIONS
# ---------------------------------

print("\nGenerating predictions...")

predictions = model.predict(dataset)

predicted_labels = np.argmax(
    predictions,
    axis=1
)

# ---------------------------------
# 5. CALCULATE ACCURACY
# ---------------------------------

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

print("\nMODEL ACCURACY")
print("----------------")
print(f"Accuracy: {accuracy * 100:.2f}%")

# ---------------------------------
# 6. CLASSIFICATION REPORT
# ---------------------------------

print("\nCLASSIFICATION REPORT")
print("----------------------")

print(
    classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1, 2, 3, 4],
        target_names=[
            "Grade 0",
            "Grade 1",
            "Grade 2",
            "Grade 3",
            "Grade 4"
        ],
        zero_division=0
    )
)

# ---------------------------------
# 7. CONFUSION MATRIX
# ---------------------------------

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=[0, 1, 2, 3, 4]
)

print("\nCONFUSION MATRIX")
print("-----------------")
print(cm)

# Save confusion matrix
cm_df = pd.DataFrame(
    cm,
    index=[f"Actual_{i}" for i in range(5)],
    columns=[f"Predicted_{i}" for i in range(5)]
)

os.makedirs("results", exist_ok=True)

cm_df.to_csv(
    "results/confusion_matrix.csv"
)

# ---------------------------------
# 8. QUADRATIC WEIGHTED KAPPA
# ---------------------------------

qwk = cohen_kappa_score(
    true_labels,
    predicted_labels,
    weights="quadratic"
)

print("\nQUADRATIC WEIGHTED KAPPA")
print("-------------------------")
print(f"QWK: {qwk:.4f}")

# ---------------------------------
# 9. SAVE PREDICTIONS
# ---------------------------------

results_df = val_df.copy()

results_df["actual_diagnosis"] = true_labels
results_df["predicted_diagnosis"] = predicted_labels

results_df.to_csv(
    "results/validation_predictions.csv",
    index=False
)

print("\nEvaluation completed!")
print("Results saved in the results folder.")
