
from pathlib import Path
from features import (
    load_image,
    extract_color,
    extract_hog,
    extract_combined
)

base_path = Path(__file__).resolve().parent

image_path = next(
    (base_path / "Dataset_clean" / "tablet").glob("*.jpg")
)

image = load_image(image_path)

color = extract_color(image)
hog_features = extract_hog(image)
combined = extract_combined(image)

print("Goruntu:", image_path.name)
print("Goruntu boyutu:", image.shape)
print("Color boyutu:", color.shape)
print("HOG boyutu:", hog_features.shape)
print("Combined boyutu:", combined.shape)
