
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# Load preprocessing report
file_path = "results/training_preprocessing_report.csv"
df = pd.read_csv(file_path)

# Keep only successfully preprocessed images
df = df[df["processed_path"].apply(os.path.exists)].copy()

# Make sure diagnosis labels are treated as classes
df["diagnosis"] = df["diagnosis"].astype(str)

print("TOTAL AVAILABLE IMAGES:", len(df))

# Stratified 80:20 split
train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["diagnosis"]
)

# Create output folder
os.makedirs("dataset_split", exist_ok=True)

# Save training and validation CSV files
train_df.to_csv(
    "dataset_split/train_data.csv",
    index=False
)

val_df.to_csv(
    "dataset_split/validation_data.csv",
    index=False
)

print("\nDATASET SPLIT COMPLETED")
print("-----------------------")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

print("\nTRAINING CLASS DISTRIBUTION")
print(train_df["diagnosis"].value_counts().sort_index())

print("\nVALIDATION CLASS DISTRIBUTION")
print(val_df["diagnosis"].value_counts().sort_index())

print("\nFiles saved in dataset_split folder.")
