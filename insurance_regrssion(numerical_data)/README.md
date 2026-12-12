# Insurance Cost Regression

A machine learning project that explores the medical insurance dataset
and predicts individual insurance charges using regression algorithms.
The project is organized into two Jupyter notebooks: the main workflow
and an optional bonus section.

## Project Overview

The goal is to predict `charges` using the available customer
information. The workflow includes exploratory data analysis, data
preprocessing, model training, validation-based model selection, and
final evaluation on a separate test set.

## Dataset

-   **Dataset:** Medical Cost Personal Dataset (Insurance)
-   **Source:** [Kaggle -- Medical Cost Personal
    Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance)
-   **File:** `insurance.csv`
-   **Target:** `charges`

The notebooks download the dataset automatically with `kagglehub`.

## Repository Contents

  -----------------------------------------------------------------------
  File                                Description
  ----------------------------------- -----------------------------------
  `part_a_1_eda_linear_knn.ipynb`     Exploratory data analysis,
                                      preprocessing, Linear Regression,
                                      KNN tuning, evaluation, and saving
                                      trained models.

  `part_a_2_bonus.ipynb`              Bonus experiments with ensemble
                                      regressors and a NumPy
                                      implementation of Linear Regression
                                      from scratch.
  -----------------------------------------------------------------------

## Technologies and Libraries

-   Python
-   NumPy
-   pandas
-   Matplotlib
-   Seaborn
-   scikit-learn
-   KaggleHub
-   joblib

## Workflow

### Part 1 --- EDA, Linear Regression, and KNN

1.  Install and import the required libraries.
2.  Download and load the insurance dataset.
3.  Explore the data using:
    -   Dataset information and missing-value checks
    -   Duplicate-row checks
    -   Descriptive statistics
    -   Histograms
    -   Box plots and scatter plots
    -   A correlation heatmap
4.  Preprocess the data:
    -   Remove duplicate rows.
    -   Encode `sex` and `smoker` as numeric values.
    -   Apply one-hot encoding to `region`.
    -   Create an `obese` feature from `bmi >= 30`.
    -   Create the interaction feature `smoker_obese`.
5.  Split the data into:
    -   70% training
    -   15% validation
    -   15% testing
6.  Standardize the features. The scaler is fitted on the training set
    only, then applied to the validation and test sets.
7.  Train a Linear Regression model.
8.  Tune the number of neighbors (`k`) for KNN by comparing validation
    R² scores for `k` values from 1 to 30.
9.  Evaluate the selected models on the test set using MAE, RMSE, and
    R².
10. Plot actual versus predicted values and save the scaler, models, and
    feature-column list in the `models/` directory.

### Part 2 --- Bonus

The bonus notebook repeats the dataset preparation and base-model
workflow, then adds:

-   **Gradient Boosting Regressor:** compares different values of
    `n_estimators` on the validation set.
-   **Bagging Regressor:** uses a Decision Tree base estimator.
-   **Voting Regressor:** combines Linear Regression, KNN, and Gradient
    Boosting predictions.
-   **Linear Regression from Scratch:** implements the model using NumPy
    and gradient descent, then compares its validation performance and
    coefficients with scikit-learn's Linear Regression.

The bonus notebook compares all six models on the test set using MAE,
RMSE, and R².

## Evaluation Metrics

-   **MAE (Mean Absolute Error):** the average absolute difference
    between actual and predicted charges.
-   **RMSE (Root Mean Squared Error):** the square root of the average
    squared prediction error; larger errors receive more weight.
-   **R² (Coefficient of Determination):** indicates how well the model
    explains the variation in the target values.

For MAE and RMSE, lower values are better. For R², a higher value is
generally better.

## Requirements

Install the libraries used by the notebooks:

``` bash
pip install kagglehub numpy pandas matplotlib seaborn scikit-learn joblib
```

You also need Jupyter Notebook or JupyterLab to run the `.ipynb` files.

## How to Run

1.  Clone or download this project.
2.  Open the project directory in Jupyter Notebook, JupyterLab, or
    Google Colab.
3.  Run `part_a_1_eda_linear_knn.ipynb` from top to bottom.
4.  To run the additional experiments, run `part_a_2_bonus.ipynb` from
    top to bottom.
5.  The notebooks download the dataset through KaggleHub when the
    data-loading cell runs.

## Saved Models

The first notebook creates a `models/` directory containing:

-   `insurance_scaler.pkl`
-   `insurance_lr.pkl`
-   `insurance_knn.pkl`
-   `insurance_columns.pkl`

These files preserve the fitted scaler, trained models, and
feature-column order for later use.

## Notes

-   Both notebooks use `random_state=42` for reproducible data splitting
    and model configurations where specified.
-   The test set is kept separate from model selection; validation data
    is used for tuning.
-   The notebooks report the actual evaluation results when executed. No
    performance scores are stated here because they depend on running
    the notebooks.
