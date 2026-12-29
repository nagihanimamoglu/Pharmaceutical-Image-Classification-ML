
from pathlib import Path
from PIL import Image
import pillow_avif
import pillow_jxl

dataset_path = Path(__file__).resolve().parent / "Dataset"

classes = ["tablet", "topical_cream", "capsule", "oral_liquid"]

for class_name in classes:
    folder = dataset_path / class_name

    valid = 0
    invalid = []

    for file in folder.iterdir():
        if not file.is_file():
            continue

        try:
            with Image.open(file) as img:
                img.load()

            valid += 1

        except Exception as e:
            invalid.append((file.name, str(e)))

    print(f"\n--- {class_name.upper()} ---")
    print(f"Okunabilir goruntu: {valid}")
    print(f"Okunamayan goruntu: {len(invalid)}")

    for name, error in invalid:
        print(f"  - {name}: {error}")
