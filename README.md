# Website Fingerprinting and Walkie-Talkie Defense Evaluation

## Overview

This project evaluates the effectiveness of the Walkie-Talkie defense against machine learning-based website fingerprinting attacks. Random Forest and Support Vector Machine (SVM) are used to classify websites based on encrypted network traffic characteristics.

## File Descriptions

### 1. `main.py`
Performs data preprocessing, extracts timestamps and packet directions, and generates 127 numerical features from raw traffic traces. Establishes the initial Random Forest baseline using the original dataset.

### 2. `feature_selection.py`
Performs feature importance analysis, feature-group ablation and sequential backward feature selection using Random Forest on the original dataset. Reduces the feature count from 127 to 123 based on validation macro F1.

### 3. `hyperparameter_tuning.py`
Optimizes Random Forest hyperparameters using RandomizedSearchCV with stratified 3-fold cross-validation. Uses the original dataset with 123 selected features to identify the best-performing configuration.

### 4. `walkie_talkie_evaluation.py`
Evaluates Random Forest across the Original, Half Duplex and Walkie-Talkie datasets using consistent hyperparameters. Performs experiments with 123 full features and 107 timing-independent features to measure defense effectiveness.

### 5. `svm_evaluation.py`
Implements an RBF-kernel SVM with StandardScaler and GridSearchCV for hyperparameter optimization. Evaluates all three datasets using both full and timing-independent feature configurations.

### 6. `rf_defended_tuning.py`
Performs dataset-specific Random Forest hyperparameter optimization on the Walkie-Talkie defended dataset. Compares baseline and tuned models using validation macro F1 and evaluates the selected model on the test set.

### 7. `data_integrity.py`
Examines all three datasets for invalid timestamps, packet directions, duplicate traces and cross-class traffic ambiguity. Also analyzes matched trace identifiers and estimates packet-count overhead. No machine learning model is trained.

### 8. `confusion_matrix_analysis.py`
Generates normalized confusion matrices, classification reports and individual predictions for Random Forest and SVM across all three datasets. Uses the previously selected hyperparameters with 123 features.

### 9. `visualizations.py`
Generates comparative graphs for model performance, feature engineering, hyperparameter tuning, defense effectiveness, timing-independent experiments and traffic ambiguity. Uses previously generated experimental results without additional model training.

## Datasets

- **Original (`batch`):** 9,000 monitored traffic traces across 100 website classes.
- **Half Duplex (`walkiebatch_old`):** 11,760 monitored traces, of which 10,000 are selected for the defense comparison.
- **Walkie-Talkie (`walkiebatch-defended_old`):** 10,000 monitored defended traffic traces across 100 website classes.

## Final Results

| Dataset | Random Forest Accuracy | Random Forest Macro F1 | SVM Accuracy | SVM Macro F1 |
|---|---:|---:|---:|---:|
| Original | 91.33% | 91.22% | 84.22% | 84.22% |
| Half Duplex | 91.80% | 91.74% | 86.00% | 85.81% |
| Walkie-Talkie | 52.10% | 50.68% | 49.50% | 47.87% |

Results are based on the 123-feature configurations, including defended-specific model optimization.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Dataset Source

[Tao Wang — Website Fingerprinting Datasets](https://www.cs.sfu.ca/~taowang/wf/data/)

## Conclusion

Walkie-Talkie substantially reduces website fingerprinting performance for both classifiers. However, traffic volume, direction and burst characteristics retain identifying information, allowing partial website classification even after the defense is applied.
