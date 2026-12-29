
import numpy as np
from PIL import Image
from skimage.feature import hog

IMAGE_SIZE = (128, 128)


def load_image(image_path):

    with Image.open(image_path) as img:
        img = img.convert("RGB")
        img = img.resize(IMAGE_SIZE)

        return np.array(img)


def extract_color(image):

    features = []

    for channel in range(3):

        hist, _ = np.histogram(
            image[:, :, channel],
            bins=32,
            range=(0, 256)
        )

        hist = hist.astype(np.float32)
        hist = hist / (hist.sum() + 1e-8)

        features.extend(hist)

    return np.array(features, dtype=np.float32)


def extract_hog(image):

    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        channel_axis=-1,
        feature_vector=True
    )

    return features.astype(np.float32)


def extract_combined(image):

    color = extract_color(image)
    hog_features = extract_hog(image)

    return np.concatenate([color, hog_features])
