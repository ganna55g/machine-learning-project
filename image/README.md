# Part B: Image Classification (Flowers)

Classifies flower images into 5 classes using Logistic Regression, KNN and K-Means, plus two bonus items (soft-voting ensemble and Logistic Regression from scratch with NumPy).

## Dataset

- **Name:** Flowers Recognition (Kaggle)
- **Link:** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
- **Classes (5):** daisy, dandelion, rose, sunflower, tulip
- The dataset is **not stored in this repository**. The notebook downloads it automatically with `kagglehub`.

## Folder contents

```
image/
    part_b_flowers.ipynb   main notebook (run this)
    features.py            shared IMG_SIZE and extract_features
    requirements.txt       Python packages
    models/                saved models and preprocessing objects
    reports/               result figures and tables (confusion matrices, accuracy comparison)
    README.md
```

Saved in `models/`: `scaler.pkl`, `pca.pkl`, `lr_model.pkl`, `knn_model.pkl`, `voting_model.pkl`, `kmeans.pkl`, `cluster_to_label.pkl`, `class_names.pkl`.

## How to install

```
pip install -r requirements.txt
```

## How to run the notebook

**Option 1: Google Colab (recommended)**
1. Open `part_b_flowers.ipynb` in Colab.
2. Choose Runtime, then Run all.

**Option 2: locally**
1. Install the requirements (above).
2. Open the notebook in Jupyter or VS Code and run all cells from top to bottom.

Notes:
- The cell starting with `%%writefile features.py` creates `features.py` next to the notebook. It must run before the cell that imports it.
- Downloading the dataset with `kagglehub` needs an internet connection.
- The last cell saves the models into a `models/` folder.

## Pipeline summary

1. Load images, convert BGR to RGB, resize to 64x64, normalize pixels to [0, 1].
2. Extract features: HOG (grayscale) + per-channel color histograms (16 bins each). This gives 1812 features per image (1764 HOG + 48 color).
3. Stratified split: 70% train, 15% validation, 15% test, `random_state=42`.
4. Standardize and apply PCA (100 components, whitened). Both are fitted on the training set only.
5. Tune on the validation set: `C` for Logistic Regression, `k` for KNN.
6. K-Means with 5 clusters fitted on training data. Each cluster is mapped to its most frequent true label. Accuracy and Silhouette score are reported.
7. Bonus: soft-voting ensemble (LR + KNN) and Logistic Regression implemented from scratch (NumPy), both compared with the scikit-learn models on the same test set.
8. Final evaluation on the test set, done once: accuracy, confusion matrix, precision/recall/F1 per class.

## Reproducibility

`random_state=42` is set in every split and model.
