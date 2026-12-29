
from pathlib import Path
import numpy as np

base_path = Path(__file__).resolve().parent

data = np.load(base_path / "extracted_features.npz")

for name in ["X_color", "X_hog", "X_combined"]:

    X = data[name]

    print(f"\n--- {name} ---")
    print("Shape:", X.shape)
    print("NaN:", np.isnan(X).sum())
    print("Infinity:", np.isinf(X).sum())
    print("Minimum:", X.min())
    print("Maximum:", X.max())

labels, counts = np.unique(
    data["labels"], return_counts=True
)

print("\nClass distribution:")

for label, count in zip(labels, counts):
    print(f"{label}: {count}")

print("\nCheck completed.")
