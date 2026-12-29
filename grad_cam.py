
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn.functional as F
from torchvision import transforms

from cnn_models import (
    create_scratch_cnn,
    create_pretrained_cnn
)

BASE_PATH = Path(__file__).resolve().parent

OUTPUT_PATH = BASE_PATH / "results" / "grad_cam"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None

        self.handle = target_layer.register_forward_hook(
            self.save_activations
        )

    def save_activations(self, module, inputs, output):

        self.activations = output

    def generate(self, image_tensor):

        self.model.zero_grad(set_to_none=True)

        image_tensor = image_tensor.requires_grad_(True)

        outputs = self.model(image_tensor)

        predicted_class = outputs.argmax(dim=1).item()

        score = outputs[0, predicted_class]

        gradients = torch.autograd.grad(
            score, self.activations
        )[0]

        weights = gradients.mean(
            dim=(2, 3), keepdim=True
        )

        cam = (
            weights * self.activations
        ).sum(dim=1, keepdim=True)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam -= cam.min()
        cam /= cam.max() + 1e-8

        return cam, predicted_class

    def close(self):

        self.handle.remove()


def load_model(name):

    if name == "scratch_cnn":

        model = create_scratch_cnn()
        target_layer = model.features[10]

    else:

        model = create_pretrained_cnn()
        target_layer = model.features[-1]

    checkpoint = torch.load(
        BASE_PATH / "models" / f"{name}.pth",
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    return model, target_layer, checkpoint["classes"]


def save_grad_cam(name, row, gradcam, classes):

    with Image.open(BASE_PATH / row["path"]) as img:

        image = img.convert("RGB").resize((224, 224))

    tensor = transform(image).unsqueeze(0).to(DEVICE)

    cam, predicted_idx = gradcam.generate(tensor)

    predicted_label = classes[predicted_idx]

    image_array = np.asarray(image) / 255.0

    heatmap = plt.get_cmap("jet")(cam)[..., :3]

    overlay = np.clip(
        0.6 * image_array + 0.4 * heatmap,
        0, 1
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM Heatmap")

    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM Overlay")

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"{name} | True: {row['label']} | "
        f"Predicted: {predicted_label} | "
        f"Type: {row['image_type']}"
    )

    plt.tight_layout()

    filename = (
        f"{name}_{row['label']}_"
        f"{row['image_type']}.png"
    )

    plt.savefig(
        OUTPUT_PATH / filename,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


def main():

    df = pd.read_csv(BASE_PATH / "dataset_split.csv")

    test_df = df[df["split"] == "test"]

    # Same test examples for both models
    samples = test_df.groupby(
        ["label", "image_type"],
        group_keys=False
    ).sample(n=1, random_state=42)

    for name in ["scratch_cnn", "mobilenet_v2"]:

        model, target_layer, classes = load_model(name)

        gradcam = GradCAM(model, target_layer)

        for _, row in samples.iterrows():

            save_grad_cam(
                name, row, gradcam, classes
            )

        gradcam.close()

    print("\nGrad-CAM completed successfully.")


if __name__ == "__main__":
    main()
