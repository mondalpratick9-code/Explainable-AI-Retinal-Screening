
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------
# 1. SETTINGS
# ---------------------------------------

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

# ---------------------------------------
# 2. LOAD TRAINING AND VALIDATION DATA
# ---------------------------------------

train_df = pd.read_csv(
    "dataset_split/train_data.csv"
)

val_df = pd.read_csv(
    "dataset_split/validation_data.csv"
)

train_paths = train_df["processed_path"].astype(str).values
train_labels = train_df["diagnosis"].astype("int32").values

val_paths = val_df["processed_path"].astype(str).values
val_labels = val_df["diagnosis"].astype("int32").values

# ---------------------------------------
# 3. CLASS WEIGHTS
# ---------------------------------------

classes = np.unique(train_labels)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_labels
)

class_weights = {
    int(c): float(w)
    for c, w in zip(classes, weights)
}

# ---------------------------------------
# 4. IMAGE LOADING
# ---------------------------------------

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_png(
        image,
        channels=3
    )

    image = tf.ensure_shape(
        image,
        [IMAGE_SIZE, IMAGE_SIZE, 3]
    )

    image = tf.cast(image, tf.float32)

    return image, label


AUTOTUNE = tf.data.AUTOTUNE

train_dataset = tf.data.Dataset.from_tensor_slices(
    (train_paths, train_labels)
)

train_dataset = train_dataset.shuffle(
    len(train_paths),
    seed=42
)

train_dataset = train_dataset.map(
    load_image,
    num_parallel_calls=AUTOTUNE
)

train_dataset = train_dataset.batch(BATCH_SIZE)
train_dataset = train_dataset.prefetch(AUTOTUNE)


val_dataset = tf.data.Dataset.from_tensor_slices(
    (val_paths, val_labels)
)

val_dataset = val_dataset.map(
    load_image,
    num_parallel_calls=AUTOTUNE
)

val_dataset = val_dataset.batch(BATCH_SIZE)
val_dataset = val_dataset.prefetch(AUTOTUNE)

# ---------------------------------------
# 5. LOAD BASELINE MODEL
# ---------------------------------------

model = tf.keras.models.load_model(
    "results/baseline_mobilenetv2.keras"
)

print("Baseline model loaded!")

# ---------------------------------------
# 6. UNFREEZE LAST MOBILENETV2 LAYERS
# ---------------------------------------

base_model = model.get_layer(
    "mobilenetv2_1.00_224"
)

base_model.trainable = True

# Freeze most layers, fine-tune only last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep Batch Normalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print(
    "Trainable MobileNetV2 layers:",
    sum(layer.trainable for layer in base_model.layers)
)

# ---------------------------------------
# 7. COMPILE WITH LOW LEARNING RATE
# ---------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.00001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ---------------------------------------
# 8. CALLBACKS
# ---------------------------------------

os.makedirs("results", exist_ok=True)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "results/fine_tuned_mobilenetv2.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.000001,
        verbose=1
    )
]

# ---------------------------------------
# 9. FINE-TUNE MODEL
# ---------------------------------------

print("\nSTARTING FINE-TUNING...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ---------------------------------------
# 10. SAVE TRAINING HISTORY
# ---------------------------------------

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "results/fine_tuning_history.csv",
    index=False
)
model.save("results/fine_tuned_mobilenetv2.keras")

print("\nFINE-TUNING COMPLETED!")
print("Model saved: results/fine_tuned_mobilenetv2.keras")
print("History saved: results/fine_tuning_history.csv")
