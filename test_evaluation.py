
from evaluation import (
    calculate_metrics,
    calculate_confusion_matrix,
    evaluate_image_types
)

y_true = [
    "tablet", "capsule",
    "oral_liquid", "topical_cream",
    "tablet", "capsule",
    "oral_liquid", "topical_cream"
]

y_pred = [
    "tablet", "capsule",
    "oral_liquid", "topical_cream",
    "capsule", "capsule",
    "oral_liquid", "topical_cream"
]

image_types = [
    "pkg", "pkg", "pkg", "pkg",
    "cls", "cls", "cls", "cls"
]

print("Genel performans:")
print(calculate_metrics(y_true, y_pred))

print("\nConfusion Matrix:")
print(calculate_confusion_matrix(y_true, y_pred))

print("\nGoruntu turlerine gore performans:")
print(evaluate_image_types(
    y_true, y_pred, image_types
))
