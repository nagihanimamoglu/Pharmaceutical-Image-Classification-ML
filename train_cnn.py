
from pathlib import Path
from time import perf_counter
from copy import deepcopy

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from cnn_models import create_scratch_cnn, create_pretrained_cnn

from evaluation import (
    CLASSES,
    calculate_metrics,
    calculate_confusion_matrix,
    evaluate_image_types
)

BASE_PATH = Path(__file__).resolve().parent
MODELS_PATH = BASE_PATH / "models"
RESULTS_PATH = BASE_PATH / "results"

MODELS_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

LABEL_TO_IDX = {name: i for i, name in enumerate(CLASSES)}
IDX_TO_LABEL = {i: name for i, name in enumerate(CLASSES)}

BATCH_SIZE = 16
EPOCHS = 10
LR = 1e-3


class PharmaDataset(Dataset):

    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        with Image.open(BASE_PATH / row["path"]) as img:
            image = img.convert("RGB")

        image = self.transform(image)
        label = LABEL_TO_IDX[row["label"]]

        return image, label


def evaluate(model, loader):

    model.eval()

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(DEVICE)

            preds = model(images).argmax(dim=1).cpu()

            y_pred.extend(
                IDX_TO_LABEL[p.item()] for p in preds
            )

            y_true.extend(
                IDX_TO_LABEL[l.item()] for l in labels
            )

    return y_true, y_pred


def train_and_evaluate(
    name, model, train_loader, val_loader,
    test_loader, test_df
):

    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None
    history = []

    print(f"\nTraining: {name}")
    print(f"Device: {DEVICE}")

    start_train = perf_counter()

    for epoch in range(1, EPOCHS + 1):

        model.train()

        # Keep pretrained feature extractor frozen
        if name == "mobilenet_v2":
            model.features.eval()

        running_loss = 0.0
        correct = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

            correct += (
                outputs.argmax(dim=1) == labels
            ).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)

        val_true, val_pred = evaluate(model, val_loader)

        val_metrics = calculate_metrics(val_true, val_pred)
        val_acc = val_metrics["accuracy"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "validation_accuracy": val_acc,
            "validation_f1": val_metrics["f1"]
        })

        if val_acc > best_val_acc:

            best_val_acc = val_acc
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Val Acc: {val_acc:.4f}"
        )

    train_time = perf_counter() - start_train

    # Restore best validation checkpoint
    model.load_state_dict(best_state)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "classes": list(CLASSES),
            "image_size": 224,
            "best_epoch": best_epoch
        },
        MODELS_PATH / f"{name}.pth"
    )

    pd.DataFrame(history).to_csv(
        RESULTS_PATH / f"{name}_history.csv",
        index=False
    )

    val_true, val_pred = evaluate(model, val_loader)
    val_metrics = calculate_metrics(val_true, val_pred)

    start_inf = perf_counter()

    y_true, y_pred = evaluate(model, test_loader)

    inf_time = perf_counter() - start_inf

    metrics = calculate_metrics(y_true, y_pred)

    metrics.update({
        "model": name,
        "validation_accuracy": val_metrics["accuracy"],
        "validation_f1": val_metrics["f1"],
        "best_epoch": best_epoch,
        "training_time_s": train_time,
        "inference_time_s": inf_time,
        "inference_per_image_s": inf_time / len(y_true)
    })

    cm = calculate_confusion_matrix(y_true, y_pred)

    np.save(
        RESULTS_PATH / f"{name}_confusion_matrix.npy",
        cm
    )

    type_res = evaluate_image_types(
        y_true,
        y_pred,
        test_df["image_type"].values
    )

    type_rows = [
        {"model": name, "image_type": key, **values}
        for key, values in type_res.items()
    ]

    predictions = test_df[
        ["path", "label", "group", "image_type"]
    ].copy()

    predictions["prediction"] = y_pred

    predictions.to_csv(
        RESULTS_PATH / f"{name}_predictions.csv",
        index=False
    )

    print("\nBest epoch:", best_epoch)
    print("Test results:", metrics)
    print("PKG vs CLS:", type_res)
    print("Confusion Matrix:\n", cm)

    return metrics, type_rows


def main():

    df = pd.read_csv(BASE_PATH / "dataset_split.csv")

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "validation"]
    test_df = df[df["split"] == "test"]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    all_results = []
    all_type_results = []

    models = {
        "scratch_cnn": create_scratch_cnn,
        "mobilenet_v2": create_pretrained_cnn
    }

    for name, model_fn in models.items():

        torch.manual_seed(42)
        np.random.seed(42)

        train_loader = DataLoader(
            PharmaDataset(train_df, transform),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=torch.Generator().manual_seed(42)
        )

        val_loader = DataLoader(
            PharmaDataset(val_df, transform),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        test_loader = DataLoader(
            PharmaDataset(test_df, transform),
            batch_size=BATCH_SIZE,
            shuffle=False
        )

        metrics, type_rows = train_and_evaluate(
            name,
            model_fn(),
            train_loader,
            val_loader,
            test_loader,
            test_df
        )

        all_results.append(metrics)
        all_type_results.extend(type_rows)

        pd.DataFrame(all_results).to_csv(
            RESULTS_PATH / "cnn_results.csv",
            index=False
        )

        pd.DataFrame(all_type_results).to_csv(
            RESULTS_PATH / "cnn_image_type_results.csv",
            index=False
        )

    print("\nAll CNN experiments completed.")


if __name__ == "__main__":
    main()
