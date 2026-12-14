
import csv
import numpy as np

report_path = "results/quality_report.csv"

data = []

# Read quality report
with open(report_path, "r", newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        data.append(row)

# Metrics to summarize
metrics = [
    "brightness",
    "contrast",
    "sharpness",
    "noise_estimate",
    "entropy"
]

print("\nIMAGE QUALITY STATISTICS")
print("=========================")
print("Total images:", len(data))

for metric in metrics:

    values = np.array(
        [float(row[metric]) for row in data]
    )

    print("\n", metric.upper())
    print("-------------------------")
    print("Minimum:", round(np.min(values), 2))
    print("Maximum:", round(np.max(values), 2))
    print("Average:", round(np.mean(values), 2))
    print("Median:", round(np.median(values), 2))
    print("25th percentile:", round(np.percentile(values, 25), 2))
    print("75th percentile:", round(np.percentile(values, 75), 2))

print("\nStatistics generated successfully!")
