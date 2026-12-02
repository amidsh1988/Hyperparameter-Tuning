# Hyperparameter Tuning with Scikit-learn

This repository demonstrates hyperparameter optimization using Grid Search Cross-Validation and Randomized Search Cross-Validation.

## Project Overview

The notebook explores hyperparameter tuning for two machine learning classifiers:

- K-Nearest Neighbors (KNN)
- Decision Tree Classifier

The project uses Scikit-learn's model selection tools to identify suitable hyperparameter configurations and evaluate model performance.

## Dataset

The project uses the Breast Cancer Wisconsin dataset available through `sklearn.datasets.load_breast_cancer()`.

The dataset contains numerical features extracted from breast cancer cell nuclei and is used for binary classification.

## Notebook Workflow

1. Import the required Python libraries.
2. Load the Breast Cancer dataset.
3. Split the data into training and testing sets (80% / 20%).
4. Train a KNN classifier.
5. Apply GridSearchCV to search for the optimal number of neighbors.
6. Apply RandomizedSearchCV to optimize Decision Tree hyperparameters.
7. Evaluate the optimized Decision Tree model on the test dataset.

## Hyperparameter Optimization

### GridSearchCV – KNN

The notebook searches for the best `n_neighbors` value in the range from 1 to 49, using 5-fold cross-validation.

The existing notebook output reports:

- Best parameter: `n_neighbors = 13`
- Best cross-validation score: approximately `0.9332`

### RandomizedSearchCV – Decision Tree

The notebook searches across the following parameters:

- `max_depth`
- `max_features`
- `min_samples_leaf`

The existing notebook output reports:

- Best `max_depth`: `None`
- Best `max_features`: `3`
- Best `min_samples_leaf`: `4`
- Best cross-validation score: approximately `0.9253`
- Test score: approximately `0.9123`

These values represent the notebook's saved execution outputs and may vary when the notebook is executed under different conditions.

## Installation

Use Python 3.7 and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Notebook

```bash
jupyter notebook
```

Open `Hyperparameter Tuning.ipynb` and execute the cells in order.

## Notes

- The original notebook is preserved without code modifications.
- Dependency versions are selected to support the original Python 3.7 environment.
- The project demonstrates parameter search and cross-validation rather than a production-ready model pipeline.

## Author

Amid Seyedhashemi — [@amidsh1988](https://github.com/amidsh1988)
