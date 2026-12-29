
from pathlib import Path
import csv
import re

base_path = Path(__file__).resolve().parent
dataset_path = base_path / "Dataset_clean"

pattern = re.compile(r"(.+)_(pkg|cls)_(\d+)$")

product_aliases = {
    "glucophage500": "glucophage",
    "glucophage850": "glucophage",
    "glucophage1000": "glucophage",
    "advil200": "advil",
    "tylenol325": "tylenol",
    "pyhsiogel": "physiogel"
}

unknown_groups = {
    "cream", "krem", "repair", "ginsengcream"
}

rows = []

for folder in sorted(dataset_path.iterdir()):

    if not folder.is_dir():
        continue

    for file in sorted(folder.glob("*.jpg")):

        match = pattern.fullmatch(file.stem)

        if not match:
            print(f"Hatali isim: {file.name}")
            continue

        product, image_type, number = match.groups()

        product = product_aliases.get(product, product)

        rows.append({
            "filename": file.name,
            "path": file.relative_to(base_path).as_posix(),
            "label": folder.name,
            "group": product,
            "image_type": image_type,
            "group_verified": product not in unknown_groups
        })

output_path = base_path / "metadata.csv"

with open(output_path, "w", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=[
        "filename",
        "path",
        "label",
        "group",
        "image_type",
        "group_verified"
    ])

    writer.writeheader()
    writer.writerows(rows)

print(f"Total Image: {len(rows)}")
print("metadata.csv created.")
