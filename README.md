# Machine Learning Project

Three machine learning problems on three data types (numerical, image and text), wrapped in a single Streamlit app.

**Live demo:** https://machine-learning-project-n43ijuh2acbjbvz6frmvd2.streamlit.app/

| Part | Task | Data | Best test result |
|------|------|------|------------------|
| A. Insurance | Regression | Medical costs (tabular) | R² = 0.877 (Gradient Boosting) |
| B. Flowers | Image classification, 5 classes | Flower photos | 62.0% accuracy (Logistic Regression) |
| C. Spam | Text classification, 2 classes | YouTube comments | 95.8% accuracy (Soft Voting) |

Every part uses a 70 / 15 / 15 train / validation / test split. Hyperparameters are tuned on the validation set.

## Project structure

```
.
├── app.py
├── ML_Project_Final_Report.docx
├── README.md
├── requirements.txt
├── train_insurance.py
├── ui.py
├── image/
│   ├── features.py
│   ├── part_b_flowers.ipynb
│   ├── scratch_lr.py
│   └── models/
├── insurance_regrssion(numerical_data)/
│   ├── insurance_baseline_models.py
│   ├── insurance_eda.py
│   ├── insurance_ensemble_models.py
│   ├── insurance_linear_regression_knn.py
│   ├── insurance_preprocessing.py
│   ├── insurance_scratch_regression_comparison.py
│   ├── part_a_insurance_bonus.ipynb
│   ├── model/
│   └── models/
├── views/
│   ├── __init__.py
│   ├── flowers.py
│   ├── home.py
│   ├── insurance.py
│   └── spam.py
└── YouTube-Comment-Spam-Detector/
    ├── .gitignore
    ├── text_utils.py
    ├── train.py
    ├── models/
    ├── reports/
    └── youtube+spam+collection/
```

## Installation

```bash
pip install -r requirements.txt
pip install matplotlib seaborn jupyter      # needed for the notebooks and train.py
```

The Part A and Part C models were saved with scikit-learn 1.9.1 (the version in `requirements.txt`). The Part B models were saved with 1.6.1, so loading them with 1.9.1 shows a version warning.

## Running the GUI

From the project root:

```bash
streamlit run app.py
```

Use the sidebar to open a part, enter values, upload a flower image or type a comment. The app only loads saved models and does not retrain them.

## Running the notebooks and training scripts

**Part A**

```bash
jupyter notebook "insurance_regrssion(numerical_data)/part_a_insurance_bonus.ipynb"
python train_insurance.py                       # saves the models used by the app
python train_insurance.py path/to/insurance.csv # if you already have the data
```

**Part B** (Google Colab recommended)

Open `image/part_b_flowers.ipynb` and run all cells. It downloads the dataset with `kagglehub` and saves the models to `models/` in the working directory. Copy them to `image/models/` to use them in the app.

**Part C**

```bash
cd YouTube-Comment-Spam-Detector
python train.py
```

## Datasets

| Part | Dataset | Source |
|------|---------|--------|
| A | Medical Cost Personal Dataset | https://www.kaggle.com/datasets/mirichoi0218/insurance |
| B | Flowers Recognition | https://www.kaggle.com/datasets/alxmamaev/flowers-recognition |
| C | YouTube Spam Collection | https://archive.ics.uci.edu/dataset/380/youtube+spam+collection |

The Part A and B datasets are downloaded by the code. The Part C CSV files are included in the repository.

## Results on the test set

### Part A: Regression (201 rows)

| Model | MAE | RMSE | R² |
|-------|----:|-----:|---:|
| Linear Regression | 2,490 | 4,686 | 0.871 |
| KNN (k = 18) | 3,084 | 5,080 | 0.849 |
| Bagging | 2,450 | 4,632 | 0.874 |
| Gradient Boosting | 2,450 | 4,589 | **0.877** |
| Voting | 2,522 | 4,675 | 0.872 |
| Linear Regression (NumPy) | 2,490 | 4,686 | 0.871 |

Preprocessing: duplicate removal, categorical encoding, two engineered features (`obese`, `smoker_obese`) and standardization.

### Part B: Image classification (648 images)

| Model | Accuracy |
|-------|---------:|
| Logistic Regression | **62.0%** |
| Soft Voting (LR + KNN) | 60.6% |
| Logistic Regression (NumPy) | 58.2% |
| KNN | 52.6% |
| K-Means | 34.0% (silhouette 0.005) |

Pipeline: resize to 64×64 → HOG + HSV histograms (476 features) → StandardScaler → PCA (209 components).

### Part C: Text classification (264 comments)

| Model | Accuracy | Spam F1 |
|-------|---------:|--------:|
| Logistic Regression | 93.9% | 0.934 |
| Linear SVM | 93.9% | 0.934 |
| Soft Voting | **95.8%** | **0.956** |
| Stacking | 95.5% | 0.952 |
| Logistic Regression (NumPy) | 92.1% | 0.912 |

Features: TF-IDF with a vocabulary of 2,566 terms.

## Reproducibility

`random_state` is fixed in the data splits and in the models that use randomness: 42 for Parts A and B, and 13 for Part C.
