
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load training history
history_path = Path("results/fine_tuning_history.csv")

history = pd.read_csv(history_path)

print("Available columns:")
print(history.columns.tolist())

# Output folder
output_folder = Path("results/project_visualizations")
output_folder.mkdir(parents=True, exist_ok=True)

# -----------------------------------
# GRAPH 1: ACCURACY
# -----------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history["accuracy"],
    label="Training Accuracy",
    marker="o"
)

plt.plot(
    history["val_accuracy"],
    label="Validation Accuracy",
    marker="o"
)

plt.title("Fine-Tuning: Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_folder / "training_validation_accuracy.png",
    dpi=300
)

plt.show()
plt.close()

# -----------------------------------
# GRAPH 2: LOSS
# -----------------------------------

plt.figure(figsize=(8, 5))

plt.plot(
    history["loss"],
    label="Training Loss",
    marker="o"
)

plt.plot(
    history["val_loss"],
    label="Validation Loss",
    marker="o"
)

plt.title("Fine-Tuning: Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_folder / "training_validation_loss.png",
    dpi=300
)

plt.show()
plt.close()

print("\nTRAINING HISTORY GRAPHS GENERATED")
print("Saved inside:", output_folder)
