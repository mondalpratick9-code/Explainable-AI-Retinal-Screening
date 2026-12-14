
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Create output folder
output_folder = Path("results/project_visualizations")
output_folder.mkdir(parents=True, exist_ok=True)

# -----------------------------------
# GRAPH 1: CONFUSION MATRIX
# -----------------------------------

cm = pd.read_csv(
    "results/fine_tuned_evaluation/confusion_matrix.csv",
    index_col=0
)

plt.figure(figsize=(8, 6))

plt.imshow(cm.values, cmap="Blues")

plt.title("Confusion Matrix - Fine-Tuned MobileNetV2")
plt.xlabel("Predicted Grade")
plt.ylabel("Actual Grade")

plt.xticks(range(5), cm.columns)
plt.yticks(range(5), cm.index)

plt.colorbar(label="Number of Images")

for i in range(5):
    for j in range(5):
        plt.text(
            j, i, str(cm.iloc[i, j]),
            ha="center",
            va="center"
        )

plt.tight_layout()

plt.savefig(
    output_folder / "confusion_matrix.png",
    dpi=300
)

plt.show()
plt.close()


# -----------------------------------
# GRAPH 2: GRADE-WISE PERFORMANCE
# -----------------------------------

report = pd.read_csv(
    "results/fine_tuned_evaluation/classification_report.csv",
    index_col=0
)

grades = ["Grade 0", "Grade 1", "Grade 2", "Grade 3", "Grade 4"]

metrics = report.loc[
    grades, ["precision", "recall", "f1-score"]
]

ax = metrics.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Grade-wise Model Performance")
plt.xlabel("Disease Grade")
plt.ylabel("Score")
plt.ylim(0, 1.0)
plt.xticks(rotation=0)
plt.legend(title="Evaluation Metric")

plt.tight_layout()

plt.savefig(
    output_folder / "grade_wise_performance.png",
    dpi=300
)

plt.show()
plt.close()


# -----------------------------------
# GRAPH 3: BASELINE VS FINE-TUNED
# -----------------------------------

model_names = ["Baseline", "Fine-Tuned"]

accuracies = [74.90, 76.94]

plt.figure(figsize=(7, 5))

plt.bar(model_names, accuracies)

plt.title("Baseline vs Fine-Tuned Model Accuracy")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

for i, value in enumerate(accuracies):
    plt.text(i, value + 1, f"{value:.2f}%", ha="center")

plt.tight_layout()

plt.savefig(
    output_folder / "model_accuracy_comparison.png",
    dpi=300
)

plt.show()
plt.close()


print("\nALL VISUALIZATIONS COMPLETED")
print("--------------------------------")
print("Saved inside:", output_folder)
