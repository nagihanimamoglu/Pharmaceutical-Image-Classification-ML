
from pathlib import Path
import numpy as np
import pandas as pd
from features import load_image, extract_color, extract_hog

base_path = Path(__file__).resolve().parent

metadata = pd.read_csv(base_path / "metadata.csv")

color_list = []
hog_list = []

for i, row in metadata.iterrows():

    image_path = base_path / row["path"]

    image = load_image(image_path)

    color_list.append(extract_color(image))
    hog_list.append(extract_hog(image))

    if (i + 1) % 50 == 0:
        print(f"Islenen: {i + 1}/{len(metadata)}")

X_color = np.array(color_list)
X_hog = np.array(hog_list)

X_combined = np.concatenate(
    [X_color, X_hog], axis=1
)

np.savez_compressed(
    base_path / "extracted_features.npz",
    X_color=X_color,
    X_hog=X_hog,
    X_combined=X_combined,
    paths=metadata["path"].to_numpy(dtype=str),
    labels=metadata["label"].to_numpy(dtype=str),
    groups=metadata["group"].to_numpy(dtype=str),
    image_types=metadata["image_type"].to_numpy(dtype=str)
)

print("\nFeature extraction completed.")
print("Color:", X_color.shape)
print("HOG:", X_hog.shape)
print("Combined:", X_combined.shape)
print("File: extracted_features.npz")
