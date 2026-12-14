
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image

# ---------------------------------------
# 1. LOAD FINE-TUNED MODEL
# ---------------------------------------

model = tf.keras.models.load_model(
    "results/fine_tuned_mobilenetv2.keras"
)

print("Fine-tuned model loaded successfully!")

# ---------------------------------------
# 2. LOAD VALIDATION DATASET
# ---------------------------------------

df = pd.read_csv("dataset_split/validation_data.csv")

# Select one image for Grad-CAM
sample = df.iloc[0]

image_path = sample["processed_path"]
actual_grade = int(sample["diagnosis"])

# ---------------------------------------
# 3. LOAD AND PREPROCESS IMAGE
# ---------------------------------------

image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))

img_array = np.array(image, dtype=np.float32)

input_image = np.expand_dims(img_array, axis=0)

# ---------------------------------------
# 4. ACCESS MOBILENETV2
# ---------------------------------------

base_model = model.get_layer("mobilenetv2_1.00_224")

grad_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=[
        base_model.get_layer("out_relu").output,
        base_model.output
    ]
)

# ---------------------------------------
# 5. GENERATE GRAD-CAM
# ---------------------------------------

# Apply the model's rescaling layer
rescaled_image = model.get_layer("rescaling")(input_image)

with tf.GradientTape() as tape:

    conv_outputs, pooled_outputs = grad_model(
        rescaled_image,
        training=False
    )

    predictions = model.get_layer("dense")(
        model.get_layer("dropout")(
            pooled_outputs,
            training=False
        )
    )

    predicted_grade = tf.argmax(
        predictions[0]
    )

    class_score = predictions[:, predicted_grade]

# Calculate gradients
grads = tape.gradient(class_score, conv_outputs)

# Average gradients
weights = tf.reduce_mean(
    grads,
    axis=(1, 2)
)

# Weighted combination of feature maps
cam = tf.reduce_sum(
    weights[:, tf.newaxis, tf.newaxis, :] * conv_outputs,
    axis=-1
)

# ReLU and normalize
heatmap = tf.maximum(cam[0], 0)

heatmap = heatmap / (
    tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
)

heatmap = heatmap.numpy()

# ---------------------------------------
# 6. RESIZE HEATMAP
# ---------------------------------------

heatmap = tf.image.resize(
    heatmap[..., np.newaxis],
    (224, 224)
).numpy().squeeze()

# ---------------------------------------
# 7. DISPLAY RESULTS
# ---------------------------------------

plt.figure(figsize=(12, 5))

plt.subplot(1, 3, 1)
plt.imshow(img_array.astype("uint8"))
plt.title("Original Retinal Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(img_array.astype("uint8"))
plt.imshow(heatmap, cmap="jet", alpha=0.4)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.suptitle(
    f"Actual Grade: {actual_grade} | Predicted Grade: {int(predicted_grade)}"
)

plt.tight_layout()

# ---------------------------------------
# 8. SAVE RESULT
# ---------------------------------------

os.makedirs("results/gradcam", exist_ok=True)

save_path = "results/gradcam/gradcam_sample.png"

plt.savefig(save_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nGrad-CAM completed successfully!")
print("Actual Grade:", actual_grade)
print("Predicted Grade:", int(predicted_grade))
print("Saved:", save_path)
