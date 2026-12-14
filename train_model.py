
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight

# ---------------------------------------
# 1. BASIC SETTINGS
# ---------------------------------------

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
NUM_CLASSES = 5

print("TensorFlow:", tf.__version__)

# ---------------------------------------
# 2. LOAD DATASET CSV FILES
# ---------------------------------------

train_df = pd.read_csv("dataset_split/train_data.csv")
val_df = pd.read_csv("dataset_split/validation_data.csv")

train_paths = train_df["processed_path"].astype(str).values
train_labels = train_df["diagnosis"].astype("int32").values

val_paths = val_df["processed_path"].astype(str).values
val_labels = val_df["diagnosis"].astype("int32").values

print("\nTraining images:", len(train_paths))
print("Validation images:", len(val_paths))

# ---------------------------------------
# 3. CALCULATE CLASS WEIGHTS
# ---------------------------------------

classes = np.unique(train_labels)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_labels
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

print("\nCLASS WEIGHTS:")
print(class_weights)

# ---------------------------------------
# 4. IMAGE LOADING FUNCTION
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


# ---------------------------------------
# 5. CREATE TENSORFLOW DATASETS
# ---------------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_dataset = tf.data.Dataset.from_tensor_slices(
    (train_paths, train_labels)
)

train_dataset = train_dataset.shuffle(
    buffer_size=len(train_paths),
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

print("\nImage datasets prepared successfully!")

# ---------------------------------------
# 6. DATA AUGMENTATION
# ---------------------------------------

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.05)
])

# ---------------------------------------
# 7. LOAD MOBILENETV2
# ---------------------------------------

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
    pooling="avg"
)

# Freeze pretrained layers initially
base_model.trainable = False

# ---------------------------------------
# 8. BUILD CLASSIFICATION MODEL
# ---------------------------------------

inputs = tf.keras.Input(
    shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

x = data_augmentation(inputs)

# MobileNetV2 expects pixel values in [-1, 1]
x = tf.keras.layers.Rescaling(
    1.0 / 127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = tf.keras.Model(
    inputs=inputs,
    outputs=outputs
)

# ---------------------------------------
# 9. COMPILE MODEL
# ---------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------------------------------
# 10. SAVE BEST MODEL
# ---------------------------------------

os.makedirs("results", exist_ok=True)

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        "results/best_mobilenetv2.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.00001,
        verbose=1
    )
]

# ---------------------------------------
# 11. TRAIN MODEL
# ---------------------------------------

print("\nSTARTING MODEL TRAINING...\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=callbacks
)

# ---------------------------------------
# 12. SAVE TRAINING HISTORY
# ---------------------------------------

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "results/training_history.csv",
    index=False
)

print("\nTRAINING COMPLETED!")
print("Best model: results/best_mobilenetv2.keras")
print("Training history: results/training_history.csv")
