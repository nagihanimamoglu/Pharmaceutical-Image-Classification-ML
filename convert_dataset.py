
from pathlib import Path
from PIL import Image, ImageOps
import pillow_avif
import pillow_jxl

base_path = Path(__file__).resolve().parent

source_path = base_path / "Dataset"
target_path = base_path / "Dataset_clean"


excluded_path = base_path / "excluded_images.txt"

excluded_images = {
    line.strip().lower().replace("\\", "/")
    for line in excluded_path.read_text(
        encoding="utf-8"
    ).splitlines()
    if line.strip()
}

classes = ["tablet", "topical_cream", "capsule", "oral_liquid"]

for class_name in classes:

    source_folder = source_path / class_name
    target_folder = target_path / class_name

    target_folder.mkdir(parents=True, exist_ok=True)

    converted = 0
    errors = 0
    excluded = 0
    used_names = set()

    for file in sorted(source_folder.iterdir()):

        if not file.is_file():
            continue

        try:
            with Image.open(file) as img:

                img = ImageOps.exif_transpose(img)

                rgba = img.convert("RGBA")
                background = Image.new("RGBA", rgba.size, "white")
                img = Image.alpha_composite(
                    background, rgba
                ).convert("RGB")

                name = file.stem.lower().strip()
                new_name = name + ".jpg"

                counter = 1

                while new_name in used_names:
                    new_name = f"{name}_dup{counter}.jpg"
                    counter += 1

                used_names.add(new_name)

                
                relative_name = f"{class_name}/{new_name}"

                if relative_name in excluded_images:
                    excluded += 1
                    continue

                img.save(
                    target_folder / new_name,
                    "JPEG",
                    quality=95
                )

                converted += 1

        except Exception as e:
            errors += 1
            print(f"Error: {file.name} - {e}")

    print(f"\n--- {class_name.upper()} ---")
    print(f"Converted: {converted}")
    print(f"Excluded: {excluded}")
    print(f"Errors: {errors}")

print("\nConversion completed.")