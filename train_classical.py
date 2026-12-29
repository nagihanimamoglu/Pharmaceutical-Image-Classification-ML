
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from classical_models import create_random_forest, create_mlp

from training_utils import train_model, predict_model

from evaluation import (
    calculate_metrics,
    calculate_confusion_matrix,
    evaluate_image_types
)

BASE_PATH = Path(__file__).resolve().parent

MODELS_PATH = BASE_PATH / "models"
RESULTS_PATH = BASE_PATH / "results"

MODELS_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)


split_df = pd.read_csv(BASE_PATH / "dataset_split.csv")

features = np.load(BASE_PATH / "extracted_features.npz")

feature_df = pd.DataFrame({
    "path": features["paths"],
    "feature_label": features["labels"],
    "feature_index": np.arange(len(features["paths"]))
})


df = split_df.merge(
    feature_df,
    on="path",
    how="left",
    validate="one_to_one"
)

if df["feature_index"].isna().any():
    raise ValueError("Missing image features.")

if not (df["label"] == df["feature_label"]).all():
    raise ValueError("Feature label mismatch.")

indices = df["feature_index"].to_numpy(dtype=int)

X_dict = {
    "color": features["X_color"][indices],
    "hog": features["X_hog"][indices],
    "combined": features["X_combined"][indices]
}

y = df["label"].to_numpy()
splits = df["split"].to_numpy()
image_types = df["image_type"].to_numpy()

train_mask = splits == "train"
val_mask = splits == "validation"
test_mask = splits == "test"

models = {
    "rf": create_random_forest,
    "mlp": create_mlp
}

all_results = []
type_results = []

for feat_name, X_all in X_dict.items():

    X_train = X_all[train_mask]
    X_val = X_all[val_mask]
    X_test = X_all[test_mask]

    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    types_test = image_types[test_mask]

    for model_name, model_fn in models.items():

        name = f"{model_name}_{feat_name}"

        print(f"\n{'=' * 50}")
        print(f"Training: {name}")
        print(f"{'=' * 50}")

        model = model_fn()

        model, train_time = train_model(
            model, X_train, y_train
        )

        val_pred = model.predict(X_val)

        val_metrics = calculate_metrics(
            y_val, val_pred
        )

        y_pred, inf_time, inf_per_img = predict_model(
            model, X_test
        )

        metrics = calculate_metrics(y_test, y_pred)

        metrics.update({
            "model": name,
            "validation_accuracy": val_metrics["accuracy"],
            "validation_f1": val_metrics["f1"],
            "training_time_s": train_time,
            "inference_time_s": inf_time,
            "inference_per_image_s": inf_per_img
        })

        all_results.append(metrics)

        
        image_results = evaluate_image_types(
            y_test, y_pred, types_test
        )

        for image_type, values in image_results.items():

            type_results.append({
                "model": name,
                "image_type": image_type,
                **values
            })

        
        cm = calculate_confusion_matrix(
            y_test, y_pred
        )

        np.save(
            RESULTS_PATH / f"{name}_confusion_matrix.npy",
            cm
        )

        
        prediction_df = df.loc[
            test_mask,
            ["path", "label", "group", "image_type"]
        ].copy()

        prediction_df["prediction"] = y_pred

        prediction_df.to_csv(
            RESULTS_PATH / f"{name}_predictions.csv",
            index=False
        )

      
        joblib.dump(
            model,
            MODELS_PATH / f"{name}.joblib"
        )

        print(metrics)
        print("PKG vs CLS:", image_results)
        print("Confusion Matrix:\n", cm)


pd.DataFrame(all_results).to_csv(
    RESULTS_PATH / "classical_results.csv",
    index=False
)

pd.DataFrame(type_results).to_csv(
    RESULTS_PATH / "classical_image_type_results.csv",
    index=False
)

print("\nAll classical experiments completed.")
