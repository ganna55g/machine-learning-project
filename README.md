# Machine Learning Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://machine-learning-project-n43ijuh2acbjbvz6frmvd2.streamlit.app/)

🔗 **Live demo:** https://machine-learning-project-n43ijuh2acbjbvz6frmvd2.streamlit.app/

Three classic machine learning tasks on three different data types, wrapped in a single Streamlit app.

| Part | Task | Data | Best test result |
|------|------|------|------------------|
| **A. Insurance** | Regression | Tabular (medical costs) | R² = 0.877 (Boosting) |
| **B. Flowers** | Image classification | Images (5 classes) | 62.0% accuracy (Logistic Regression) |
| **C. Spam** | Text classification | YouTube comments | 95.8% accuracy (Soft Voting) |

**Same recipe in every part:** 70 / 15 / 15 train / validation / test split, hyperparameters tuned on the validation set only, test set evaluated **once**. Each part also includes a bonus: ensemble models and one algorithm written from scratch with NumPy.

---

## Project structure

```
.
├── app.py                          # Streamlit entry point (sidebar navigation)
├── ui.py                           # Shared CSS and UI helpers
├── views/                          # One page per part
│   ├── home.py
│   ├── insurance.py
│   ├── flowers.py
│   └── spam.py
├── train_insurance.py              # Trains Part A models and saves them for the app
├── requirements.txt
│
├── insurance_regrssion(numerical_data)/   # Part A
│   ├── part_a_insurance_bonus.ipynb
│   ├── models/                     # scaler, columns, models.pkl, metrics.json (used by the app)
│   └── Part_A_Numerical_Report.docx
│
├── image/                          # Part B
│   ├── part_b_flowers.ipynb
│   ├── features.py                 # IMG_SIZE + extract_features (HOG + HSV histograms)
│   ├── models/                     # scaler, PCA, LR, KNN, Voting, K-Means, ...
│   └── Report/
│
└── YouTube-Comment-Spam-Detector/  # Part C
    ├── train.py                    # Trains and evaluates all models
    ├── text_utils.py               # clean_text + ScratchLogReg
    ├── models/                     # *.joblib + results.json
    ├── reports/                    # Confusion matrices and loss curve
    └── youtube+spam+collection/    # 5 CSV files (UCI dataset)
```

---

## Quick start

Try it online: [Live demo](https://machine-learning-project-n43ijuh2acbjbvz6frmvd2.streamlit.app/)

Or run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

> The saved models were pickled with a specific scikit-learn version. `requirements.txt` pins `scikit-learn==1.6.1`, the version the saved models were created with. A different version may fail to load them (or warn).

---

## Part A: Medical Insurance Cost (Regression)

- **Dataset:** [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) (target: `charges`)
- **Preprocessing:** drop duplicates, encode `sex` and `smoker`, one-hot `region`, add `obese` (BMI ≥ 30) and the interaction `smoker_obese`, standardize (scaler fitted on train only).
- **Models:** Linear Regression, KNN (k tuned on validation), Bagging (Decision Trees), Gradient Boosting (`n_estimators` tuned), Voting (LR + KNN + GB).
- **Bonus:** Linear Regression from scratch (NumPy, gradient descent).

Test results (201 rows):

| Model | MAE | RMSE | R² |
|-------|----:|-----:|---:|
| Linear Regression | 2,490 | 4,686 | 0.871 |
| KNN (k = 18) | 3,084 | 5,080 | 0.849 |
| Bagging | 2,450 | 4,632 | 0.874 |
| Boosting (n = 100) | 2,450 | 4,589 | **0.877** |
| Voting | 2,522 | 4,675 | 0.872 |

Retrain and refresh the app's models:

```bash
python train_insurance.py                    # downloads the data with kagglehub
python train_insurance.py path/to/insurance.csv
```

---

## Part B: Flower Classification (Images)

- **Dataset:** [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition): daisy, dandelion, rose, sunflower, tulip (not stored in the repo, downloaded in the notebook with `kagglehub`).
- **Pipeline:** resize to 64×64 → features (HOG on grayscale + HSV histograms, 476 features) → StandardScaler → PCA (95% variance, 209 components) → classifier.
- **Models:** Logistic Regression, KNN, K-Means (clusters mapped to labels), Soft Voting (LR + KNN).
- **Bonus:** Logistic Regression from scratch (NumPy).

Test results (648 images):

| Model | Accuracy |
|-------|---------:|
| **Logistic Regression** | **62.0%** |
| Voting (LR + KNN) | 60.6% |
| Logistic Regression (scratch) | 58.2% |
| KNN | 52.6% |
| K-Means (5 clusters) | 34.0% (silhouette 0.005) |

Hand-crafted features (HOG + color) reach about 62% on this dataset. A CNN would be the natural next step.

Training lives in `image/part_b_flowers.ipynb` (Colab recommended). The last cell saves everything into `image/models/`.

---

## Part C: YouTube Comment Spam Detector (Text)

- **Dataset:** [YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube+spam+collection) (5 CSVs, already included).
- **Cleaning:** HTML unescape, lowercase, URLs → `url` token, strip tags, drop numbers/punctuation and stop words.
- **Features:** TF-IDF (vocabulary of 2,566 terms).
- **Models:** Logistic Regression, Linear SVM (both tuned on validation), Soft Voting, Stacking.
- **Bonus:** Logistic Regression from scratch (NumPy, in `text_utils.py`).

Test results (264 comments):

| Model | Accuracy | Spam F1 |
|-------|---------:|--------:|
| Logistic Regression | 93.9% | 0.934 |
| Linear SVM | 93.9% | 0.934 |
| **Voting (soft)** | **95.8%** | **0.956** |
| Stacking | 95.5% | 0.952 |
| LR from scratch | 92.1% | 0.912 |

Retrain (run from inside the folder, since paths are relative):

```bash
cd YouTube-Comment-Spam-Detector
python train.py
```

---

## Tech stack

Python · Streamlit · scikit-learn · NumPy · pandas · SciPy · scikit-image · OpenCV · Pillow · joblib · kagglehub

## Notes

- `random_state=42` is used everywhere for reproducibility.
- The test set is never used for model selection.
- The app only loads saved models; it does not retrain anything.