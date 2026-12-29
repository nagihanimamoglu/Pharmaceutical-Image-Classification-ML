
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import numpy as np

CLASSES = [
    "tablet",
    "capsule",
    "oral_liquid",
    "topical_cream"
]


def calculate_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0
        )
    }


def calculate_confusion_matrix(y_true, y_pred):

    return confusion_matrix(
        y_true,
        y_pred,
        labels=CLASSES
    )


def evaluate_image_types(y_true, y_pred, image_types):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    image_types = np.asarray(image_types)

    results = {}

    for image_type in ["pkg", "cls"]:

        mask = image_types == image_type

        if mask.sum() > 0:

            results[image_type] = calculate_metrics(
                y_true[mask],
                y_pred[mask]
            )

            results[image_type]["count"] = int(mask.sum())

    return results
