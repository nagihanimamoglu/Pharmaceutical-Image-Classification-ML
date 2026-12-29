from pathlib import Path
from time import perf_counter

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from cnn_models import create_pretrained_cnn, create_scratch_cnn
from features import extract_color, extract_combined, extract_hog
from grad_cam import GradCAM

BASE_PATH = Path(__file__).resolve().parent
MODELS_PATH = BASE_PATH / "models"
DEVICE = torch.device("cpu")

CLASS_NAMES = ["tablet", "capsule", "oral_liquid", "topical_cream"]

cnn_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_classical_model(name):
    return joblib.load(MODELS_PATH / f"{name}.joblib")


@st.cache_resource
def load_cnn_model(name):
    if name == "scratch_cnn":
        model = create_scratch_cnn()
        target_layer = model.features[10]
    else:
        model = create_pretrained_cnn()
        target_layer = model.features[-1]

    checkpoint = torch.load(MODELS_PATH / f"{name}.pth", map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, target_layer, checkpoint["classes"]


def extract_classical_feature(pil_image, feat_type):
    img_np = np.asarray(pil_image.convert("RGB").resize((128, 128)))
    if feat_type == "color":
        return extract_color(img_np)
    if feat_type == "hog":
        return extract_hog(img_np)
    return extract_combined(img_np)


st.set_page_config(page_title="Pharmaceutical Dosage Form Classifier", layout="wide")
st.title("Pharmaceutical Dosage Form Classification Demo")
st.caption("BLM22325 - Introduction to Machine Learning | Classical ML vs. CNN & Grad-CAM")

uploaded_file = st.file_uploader("Upload a medicine image (JPG / PNG)", type=["jpg", "jpeg", "png"])

col_left, col_right = st.columns(2)

with col_left:
    classical_choice = st.selectbox(
        "Classical ML Model",
        ["mlp_hog", "rf_combined", "mlp_combined", "rf_hog", "rf_color", "mlp_color"],
        index=0,
    )
with col_right:
    cnn_choice = st.selectbox(
        "Deep Learning (CNN) Model",
        ["mobilenet_v2", "scratch_cnn"],
        index=0,
    )

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=260)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader(f"Classical Model: {classical_choice}")
        feat_type = classical_choice.split("_", 1)[1]
        model = load_classical_model(classical_choice)

        t0 = perf_counter()
        feat_vec = extract_classical_feature(image, feat_type).reshape(1, -1)
        pred = model.predict(feat_vec)[0]
        probs = model.predict_proba(feat_vec)[0] if hasattr(model, "predict_proba") else None
        elapsed_ms = (perf_counter() - t0) * 1000

        st.metric("Prediction", pred, delta=f"{elapsed_ms:.1f} ms")
        if probs is not None:
            prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs}).set_index("Class")
            st.bar_chart(prob_df)

    with c2:
        st.subheader(f"CNN Model: {cnn_choice}")
        cnn_model, target_layer, classes = load_cnn_model(cnn_choice)

        resized = image.resize((224, 224))
        tensor = cnn_transform(resized).unsqueeze(0).to(DEVICE)

        t0 = perf_counter()
        with torch.no_grad():
            logits = cnn_model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred_idx = int(np.argmax(probs))
        elapsed_ms = (perf_counter() - t0) * 1000

        st.metric("Prediction", classes[pred_idx], delta=f"{elapsed_ms:.1f} ms")
        prob_df = pd.DataFrame({"Class": classes, "Probability": probs}).set_index("Class")
        st.bar_chart(prob_df)

    st.divider()
    st.subheader(f"Grad-CAM Visualization ({cnn_choice})")

    gradcam = GradCAM(cnn_model, target_layer)
    cam, _ = gradcam.generate(cnn_transform(image.resize((224, 224))).unsqueeze(0).to(DEVICE))
    gradcam.close()

    img_arr = np.asarray(image.resize((224, 224))) / 255.0
    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    overlay = np.clip(0.6 * img_arr + 0.4 * heatmap, 0, 1)

    g1, g2, g3 = st.columns(3)
    g1.image(image.resize((224, 224)), caption="Original Image", use_container_width=True)
    g2.image(heatmap, caption="Grad-CAM Heatmap", use_container_width=True)
    g3.image(overlay, caption="Grad-CAM Overlay", use_container_width=True)