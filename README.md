# Pharmaceutical Image Classification Benchmark & Web App (Python)

An end-to-end Machine Learning and Computer Vision project classifying pharmaceutical dosage forms (`tablet`, `capsule`, `oral_liquid`, `topical_cream`) using a custom-curated dataset, complete with explainable AI visualizations and an interactive web interface.

## Key Features & Technical Details
- **Custom Dataset & Preprocessing:** Manually curated and cleaned dataset with duplicate filtering and group-based splitting to prevent data leakage.
- **Model Comparison:** Evaluated 8 distinct models—including Transfer Learning (**MobileNetV2**, achieving **90.53% accuracy**), a custom **Scratch CNN**, and an **MLP with HOG features**.
- **Explainable AI (XAI):** Integrated **Grad-CAM** heatmaps to visualize and interpret model decision regions.
- **Interactive Interface:** Built a user-friendly web application using **Streamlit** (`app.py`) for real-time image inference and side-by-side model comparison.
- **Tech Stack:** Python, Deep Learning / Machine Learning, Computer Vision, Streamlit
