
from pathlib import Path
from collections import Counter
import re

base_path = Path(__file__).resolve().parent
dataset_path = base_path / "Dataset_clean"

pattern = re.compile(r"(.+)_(pkg|cls)_(\d+)$")

for folder in sorted(dataset_path.iterdir()):

    if not folder.is_dir():
        continue

    groups = Counter()
    types = Counter()
    invalid = []

    for file in sorted(folder.glob("*.jpg")):

        match = pattern.fullmatch(file.stem)

        if not match:
            invalid.append(file.name)
            continue

        product, image_type, number = match.groups()
        product_aliases = {
            "glucophage500": "glucophage",
            "glucophage850": "glucophage",
            "glucophage1000": "glucophage",
            "advil200": "advil",
            "tylenol325": "tylenol",
            "pyhsiogel": "physiogel"
        }

        product = product_aliases.get(product, product)

        groups[product] += 1
        types[image_type] += 1
    
    print(f"\n--- {folder.name.upper()} ---")
    print(f"Number of product groups: {len(groups)}")
    print(f"Packaging: {types['pkg']}")
    print(f"Close-up: {types['cls']}")
    print(f"Invalid filenames: {len(invalid)}")

    for name in invalid:
        print(f"  Invalid filename: {name}")

    print("\nProduct groups:")

    for product, count in sorted(groups.items()):
        print(f"  {product}: {count}")