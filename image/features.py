import numpy as np
from skimage.feature import hog

IMG_SIZE = 64


def extract_features(img):
    gray = img.mean(axis=2)
    hog_features = hog(gray, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    color_features = []
    for c in range(3):
        hist, _ = np.histogram(img[:, :, c], bins=16, range=(0, 1))
        color_features.extend(hist / hist.sum())
    return np.concatenate([hog_features, color_features])
