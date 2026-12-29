from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_PATH = Path(__file__).resolve().parent
RESULTS_PATH = BASE_PATH / "results"
PLOTS_PATH = RESULTS_PATH / "plots"

PLOTS_PATH.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "rf_color": "RF Color",
    "rf_hog": "RF HOG",
    "rf_combined": "RF Combined",
    "mlp_color": "MLP Color",
    "mlp_hog": "MLP HOG",
    "mlp_combined": "MLP Combined",
    "scratch_cnn": "Scratch CNN",
    "mobilenet_v2": "MobileNetV2"
}

CLASSES = [
    "Tablet",
    "Capsule",
    "Oral Liquid",
    "Topical Cream"
]



classical = pd.read_csv(
    RESULTS_PATH / "classical_results.csv"
)

cnn = pd.read_csv(
    RESULTS_PATH / "cnn_results.csv"
)

results = pd.concat(
    [classical, cnn], ignore_index=True
)

results["model_name"] = results["model"].map(MODEL_NAMES)

classical_types = pd.read_csv(
    RESULTS_PATH / "classical_image_type_results.csv"
)

cnn_types = pd.read_csv(
    RESULTS_PATH / "cnn_image_type_results.csv"
)

image_types = pd.concat(
    [classical_types, cnn_types], ignore_index=True
)

image_types["model_name"] = image_types["model"].map(
    MODEL_NAMES
)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        PLOTS_PATH / filename,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"Saved: {filename}")




fig, ax = plt.subplots(figsize=(13, 6))

x = np.arange(len(results))
width = 0.35

bars1 = ax.bar(
    x - width / 2,
    results["accuracy"] * 100,
    width,
    label="Accuracy",
    color="#4472C4"
)

bars2 = ax.bar(
    x + width / 2,
    results["f1"] * 100,
    width,
    label="Macro F1-score",
    color="#ED7D31"
)

ax.bar_label(bars1, fmt="%.1f", fontsize=8)
ax.bar_label(bars2, fmt="%.1f", fontsize=8)

ax.set_xticks(x)
ax.set_xticklabels(
    results["model_name"], rotation=25, ha="right"
)

ax.set_ylabel("Score (%)")
ax.set_ylim(0, 110)
ax.set_title("Overall Model Performance")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_plot("01_model_performance.png")



features = ["Color", "HOG", "Combined"]

rf_scores = [
    results.loc[
        results["model"] == f"rf_{feature.lower()}",
        "accuracy"
    ].iloc[0] * 100
    for feature in features
]

mlp_scores = [
    results.loc[
        results["model"] == f"mlp_{feature.lower()}",
        "accuracy"
    ].iloc[0] * 100
    for feature in features
]

fig, ax = plt.subplots(figsize=(9, 5))

x = np.arange(len(features))

bars1 = ax.bar(
    x - width / 2,
    rf_scores,
    width,
    label="Random Forest",
    color="#4472C4"
)

bars2 = ax.bar(
    x + width / 2,
    mlp_scores,
    width,
    label="MLP",
    color="#ED7D31"
)

ax.bar_label(bars1, fmt="%.1f")
ax.bar_label(bars2, fmt="%.1f")

ax.set_xticks(x)
ax.set_xticklabels(features)
ax.set_ylabel("Test Accuracy (%)")
ax.set_ylim(0, 100)
ax.set_title("Feature Ablation Study")
ax.legend()
ax.grid(axis="y", alpha=0.2)

save_plot("02_feature_ablation.png")



pivot = image_types.pivot(
    index="model_name",
    columns="image_type",
    values="accuracy"
)

pivot = pivot.reindex(results["model_name"])

pivot = pivot.rename(
    columns={
        "pkg": "Packaging",
        "cls": "Close-up"
    }
)

pivot = pivot[["Packaging", "Close-up"]] * 100

ax = pivot.plot(
    kind="bar",
    figsize=(13, 6),
    color=["#4472C4", "#70AD47"]
)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", fontsize=8)

ax.set_title("Packaging vs Close-up Performance")
ax.set_ylabel("Accuracy (%)")
ax.set_xlabel("")
ax.set_ylim(0, 110)

plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.2)

save_plot("03_image_type_comparison.png")



fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    results["model_name"],
    results["training_time_s"],
    color="#4472C4"
)

ax.set_yscale("log")
ax.set_ylabel("Training Time (seconds, log scale)")
ax.set_title("Recorded Training Time Comparison")

plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.2)

save_plot("04_training_time.png")



fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    results["model_name"],
    results["inference_per_image_s"] * 1000,
    color="#70AD47"
)

ax.set_yscale("log")
ax.set_ylabel("Time per Image (ms, log scale)")
ax.set_title("Recorded Inference Time Comparison")

plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", alpha=0.2)

save_plot("05_inference_time.png")



for model in ["scratch_cnn", "mobilenet_v2"]:

    history = pd.read_csv(
        RESULTS_PATH / f"{model}_history.csv"
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        history["epoch"],
        history["train_accuracy"] * 100,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        history["epoch"],
        history["validation_accuracy"] * 100,
        marker="s",
        label="Validation Accuracy"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"{MODEL_NAMES[model]} Learning Curve")
    plt.xticks(history["epoch"])
    plt.ylim(0, 105)
    plt.legend()
    plt.grid(alpha=0.3)

    save_plot(f"06_{model}_learning_curve.png")

    plt.figure(figsize=(9, 5))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        color="#C0504D"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title(f"{MODEL_NAMES[model]} Training Loss")
    plt.xticks(history["epoch"])
    plt.grid(alpha=0.3)

    save_plot(f"07_{model}_training_loss.png")



for model in results["model"]:

    cm = np.load(
        RESULTS_PATH / f"{model}_confusion_matrix.npy"
    )

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))

    ax.set_xticklabels(
        CLASSES, rotation=25, ha="right"
    )

    ax.set_yticklabels(CLASSES)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(
        f"{MODEL_NAMES[model]} Confusion Matrix"
    )

    threshold = cm.max() / 2

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold
                else "black"
            )

    save_plot(f"08_{model}_confusion_matrix.png")



table = results[
    [
        "model_name",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "validation_accuracy",
        "validation_f1",
        "training_time_s",
        "inference_time_s",
        "inference_per_image_s"
    ]
].copy()

table = table.rename(columns={"model_name": "model"})

table.to_csv(
    PLOTS_PATH / "combined_results.csv",
    index=False
)

print("\nCombined results table saved.")
print("All plots generated successfully.")