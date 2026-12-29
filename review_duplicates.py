
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

base_path = Path(__file__).resolve().parent
dataset_path = base_path / "Dataset_clean"

report = (base_path / "duplicates_report.txt").read_text(
    encoding="utf-8"
)

pairs = []

for block in report.strip().split("\n\n"):
    lines = block.splitlines()

    if len(lines) == 3:
        pairs.append((lines[1], lines[2]))

if not pairs:
    print("Supheli goruntu bulunamadi.")
    raise SystemExit

fig, axes = plt.subplots(
    len(pairs), 2,
    figsize=(10, 3 * len(pairs)),
    squeeze=False
)

for i, (first, second) in enumerate(pairs):

    for j, name in enumerate([first, second]):

        with Image.open(dataset_path / name) as img:
            axes[i, j].imshow(img)

        axes[i, j].set_title(
            f"Cift {i+1}: {Path(name).name}",
            fontsize=10
        )

        axes[i, j].axis("off")

plt.tight_layout()

plt.savefig(
    base_path / "duplicate_comparison.png",
    dpi=150
)

plt.show()
