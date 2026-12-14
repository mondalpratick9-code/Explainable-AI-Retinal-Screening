
import pandas as pd

file_path = "results/training_quality_report.csv"

df = pd.read_csv(file_path)

quality_columns = [
    "brightness",
    "contrast",
    "sharpness",
    "noise",
    "entropy"
]

print("TRAINING DATASET QUALITY SUMMARY")
print("--------------------------------")

print("\nTotal images:", len(df))

print("\nQUALITY STATISTICS")
print(df[quality_columns].describe().round(2))

print("\nAVERAGE QUALITY BY DIAGNOSIS")
print(df.groupby("diagnosis")[quality_columns].mean().round(2))

print("\nSummary completed!")
