from pathlib import Path

import numpy as np
import pandas as pd

BASE_PATH = Path(__file__).resolve().parent

RANDOM_STATE = 42
N_TRIALS = 5000

CLASSES = [
    "tablet",
    "capsule",
    "oral_liquid",
    "topical_cream"
]

SPLITS = ["train", "validation", "test"]
RATIOS = np.array([0.70, 0.15, 0.15])

metadata = pd.read_csv(BASE_PATH / "metadata.csv")


metadata = metadata[
    metadata["group_verified"] == True
].copy()

metadata = metadata.reset_index(drop=True)

if set(metadata["label"]) != set(CLASSES):
    raise ValueError("Dört sınıfın da verileri bulunmalıdır.")


metadata["stratum"] = (
    metadata["label"] + "_" + metadata["image_type"]
)

strata = [
    f"{label}_{image_type}"
    for label in CLASSES
    for image_type in ["pkg", "cls"]
]

group_counts = pd.crosstab(
    metadata["group"],
    metadata["stratum"]
).reindex(columns=strata, fill_value=0)

groups = group_counts.index.to_numpy()
counts = group_counts.to_numpy()

totals = counts.sum(axis=0)

if np.any(totals == 0):
    raise ValueError("Bazı sınıf ve görüntü türleri eksik.")

targets = RATIOS[:, None] * totals[None, :]

rng = np.random.default_rng(RANDOM_STATE)

best_score = float("inf")
best_assignment = None

for _ in range(N_TRIALS):

    assignment = rng.choice(
        3,
        size=len(groups),
        p=RATIOS
    )

    actual = np.zeros_like(targets)

    for i in range(3):
        actual[i] = counts[assignment == i].sum(axis=0)

    
    if np.any(actual == 0):
        continue

    score = np.mean(
        ((actual - targets) / targets) ** 2
    )

    if score < best_score:
        best_score = score
        best_assignment = assignment.copy()

if best_assignment is None:
    raise ValueError("Uygun veri ayrımı bulunamadı.")

group_to_split = {
    group: SPLITS[split]
    for group, split in zip(groups, best_assignment)
}

metadata["split"] = metadata["group"].map(group_to_split)


assert metadata.groupby("group")["split"].nunique().max() == 1

metadata = metadata.drop(columns=["stratum"])

metadata.to_csv(
    BASE_PATH / "dataset_split.csv",
    index=False
)

print("\nSplit distribution:")
print(metadata["split"].value_counts())

print("\nClass distribution:")
print(pd.crosstab(metadata["label"], metadata["split"]))

print("\nImage type distribution:")
print(pd.crosstab(metadata["image_type"], metadata["split"]))

print("\nGroup leakage: NONE")
print("dataset_split.csv created successfully.")