import numpy as np
import cv2
from skimage.feature import hog

IMG_SIZE = 64


def extract_features(img):
    gray = img.mean(axis=2)
    hog_features = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))

    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hs, _, _ = np.histogram2d(hsv[:, :, 0].ravel(), hsv[:, :, 1].ravel(),
                              bins=[18, 8], range=[[0, 180], [0, 256]])
    hs = (hs / hs.sum()).ravel()
    v, _ = np.histogram(hsv[:, :, 2], bins=8, range=(0, 256))
    v = v / v.sum()

    return np.concatenate([hog_features, hs, v])
