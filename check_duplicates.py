
from pathlib import Path
from PIL import Image
import imagehash
import hashlib
from itertools import combinations

base_path = Path(__file__).resolve().parent
dataset_path = base_path / "Dataset_clean"

images = []

for file in sorted(dataset_path.rglob("*.jpg")):

    with Image.open(file) as img:
        perceptual_hash = imagehash.phash(img)

        rgb = img.convert("RGB")
        pixel_hash = hashlib.sha256(
            str(rgb.size).encode() + rgb.tobytes()
        ).hexdigest()

    images.append((file, pixel_hash, perceptual_hash))

exact_count = 0
near_count = 0

report_path = base_path / "duplicates_report.txt"

with open(report_path, "w", encoding="utf-8") as report:

    for first, second in combinations(images, 2):

        file1, hash1, phash1 = first
        file2, hash2, phash2 = second

        distance = phash1 - phash2

        if hash1 == hash2:
            exact_count += 1
            status = "EXACT DUPLICATE"

        elif distance <= 5:
            near_count += 1
            status = "NEAR DUPLICATE"

        else:
            continue

        report.write(
            f"{status} | Distance: {distance}\n"
            f"{file1.relative_to(dataset_path)}\n"
            f"{file2.relative_to(dataset_path)}\n\n"
        )

print(f"Checked images: {len(images)}")
print(f"Exact duplicate pairs: {exact_count}")
print(f"Near-duplicate pairs: {near_count}")
print("Report: duplicates_report.txt")
