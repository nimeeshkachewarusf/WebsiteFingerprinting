# Website Fingerprinting and Walkie-Talkie Defense Evaluation

## Overview

This project investigates the effectiveness of the Walkie-Talkie defense against machine learning-based website fingerprinting attacks using Random Forest and Support Vector Machine (SVM).

The project involves data preprocessing, feature engineering, feature selection, hyperparameter optimization and model evaluation across three network traffic datasets: Original, Half Duplex and Walkie-Talkie.

The primary objective is to evaluate how traffic obfuscation affects classification performance and determine whether structural traffic characteristics remain identifiable after removing timing-dependent features.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn

## Datasets

The publicly available website fingerprinting datasets can be downloaded from:

https://www.cs.sfu.ca/~taowang/wf/data/

| Dataset | Total Monitored Traces | Traces Used |
|---|---:|---:|
| Original | 9,000 | 9,000 |
| Half Duplex | 11,760 | 10,000 |
| Walkie-Talkie | 10,000 | 10,000 |

The project uses closed-world classification across 100 website classes. Common trace IDs are selected between the Half Duplex and Walkie-Talkie datasets to ensure consistent dataset partitions and improve experimental comparability.

## Installation and Setup

### Step 1: Download the repository

Clone or download this GitHub repository and open a terminal in the project directory.

### Step 2: Install dependencies

```bash
pip install -r requirements.txt
```

Alternatively, install the required libraries directly:

```bash
pip install numpy pandas scikit-learn
```

### Step 3: Download and extract the datasets

Download the following archives from the dataset source and ensure the extracted folders have the specified names.

| Dataset Archive | Required Folder Name |
|---|---|
| knndata.zip | batch |
| walkiebatch.zip | walkiebatch_old |
| walkiebatch-defended.zip | walkiebatch-defended_old |

Place all three dataset folders in the same directory as the Python scripts. Ensure the individual traffic trace files are directly accessible within their corresponding folders.

### Step 4: Verify the directory structure

```text
WebsiteFingerprinting/
├── README.md
├── LICENSE
├── requirements.txt
├── main.py
├── feature_selection.py
├── hyperparameter_tuning.py
├── walkie_talkie_evaluation.py
├── svm_evaluation.py
├── rf_defended_tuning.py
├── batch/
├── walkiebatch_old/
└── walkiebatch-defended_old/
```

The raw datasets are not included in the GitHub repository and must be downloaded separately.

All required intermediate and experimental CSV files are automatically generated during execution.

## How to Run

Execute the following commands in order from the project directory:

```bash
python main.py
python feature_selection.py
python hyperparameter_tuning.py
python walkie_talkie_evaluation.py
python svm_evaluation.py
python rf_defended_tuning.py
```

### 1. main.py

Processes raw network traffic traces and extracts 127 numerical features. Includes reusable functions for reading traffic traces and performing feature extraction.

Trains and evaluates the optimized Random Forest classifier on the original dataset using 123 selected features. Also calculates feature importance scores.

### 2. feature_selection.py

Performs feature-group ablation and sequential backward feature selection using Random Forest. Evaluates the contribution of different feature groups based on validation macro F1.

Exports the selected feature dataset. In the reported experiments, removing four overall burst statistics improved validation performance and reduced the feature count from 127 to 123.

### 3. hyperparameter_tuning.py

Optimizes Random Forest hyperparameters on the original dataset using RandomizedSearchCV with stratified three-fold cross-validation.

Evaluates 30 randomly selected hyperparameter configurations using macro F1 and compares the optimized model against a baseline Random Forest.

### 4. walkie_talkie_evaluation.py

Imports the traffic-reading and feature extraction functions from main.py. Processes all three datasets and generates their corresponding feature CSV files.

Evaluates Random Forest using consistent hyperparameters across all three datasets for both full and timing-independent feature configurations. Calculates the absolute and relative reduction in classification performance caused by the defense comparison.

### 5. svm_evaluation.py

Trains and evaluates an RBF-kernel SVM across all three datasets using both feature configurations.

Uses a pipeline containing StandardScaler and SVC to perform feature scaling and classification. Optimizes C and gamma using GridSearchCV with 16 hyperparameter combinations per experiment and stratified three-fold cross-validation.

### 6. rf_defended_tuning.py

Performs additional Random Forest hyperparameter optimization specifically on Walkie-Talkie defended traffic.

Evaluates 20 randomly selected hyperparameter configurations for each feature set. Selects between the baseline and tuned models using validation macro F1 before evaluating the selected model on the test set.

## File Dependencies and Generated Outputs

The following table lists the required input files and CSV outputs for each Python script.

| Python Script | Required Input Files / Folders | Generated CSV Files |
|---|---|---|
| `main.py` | `batch/` or an existing `features_expanded.csv` | `features_expanded.csv`, `feature_importance_selected.csv` |
| `feature_selection.py` | `features_expanded.csv` | `ablation_results.csv`, `features_selected.csv` |
| `hyperparameter_tuning.py` | `features_selected.csv` | `hyperparameter_results.csv` |
| `walkie_talkie_evaluation.py` | `main.py`, `batch/`, `walkiebatch_old/`, `walkiebatch-defended_old/` (raw folders required when corresponding cached CSVs are unavailable) | `original_comparison_features.csv`, `half_duplex_comparison_features.csv`, `walkie_talkie_comparison_features.csv`, `walkie_talkie_results.csv`, `defense_effectiveness.csv` |
| `svm_evaluation.py` | `original_comparison_features.csv`, `half_duplex_comparison_features.csv`, `walkie_talkie_comparison_features.csv` | `svm_results.csv`, `svm_defense_effectiveness.csv`, six `svm_search_*.csv` files |
| `rf_defended_tuning.py` | `half_duplex_comparison_features.csv`, `walkie_talkie_comparison_features.csv` | `rf_defended_tuning_results.csv`, two `rf_defended_search_*.csv` files, two `rf_defended_importance_*.csv` files |

### SVM Search Output Files

- `svm_search_original_full_features.csv`
- `svm_search_original_timing_independent.csv`
- `svm_search_half_duplex_full_features.csv`
- `svm_search_half_duplex_timing_independent.csv`
- `svm_search_walkie_talkie_full_features.csv`
- `svm_search_walkie_talkie_timing_independent.csv`

### Defended Random Forest Search and Importance Output Files

- `rf_defended_search_full_features.csv`
- `rf_defended_search_timing_independent.csv`
- `rf_defended_importance_full_features.csv`
- `rf_defended_importance_timing_independent.csv`

### Execution Notes

- Execute main.py before feature_selection.py.
- Execute feature_selection.py before hyperparameter_tuning.py.
- Execute walkie_talkie_evaluation.py before svm_evaluation.py and rf_defended_tuning.py.
- svm_evaluation.py and rf_defended_tuning.py are independent of each other.
- main.py and walkie_talkie_evaluation.py reuse existing processed feature CSV files to avoid repeating feature extraction.
- Delete the corresponding cached feature CSV files if the raw datasets are modified and feature extraction needs to be repeated.
- Feature extraction, model training and hyperparameter optimization may take considerable time depending on available computational resources.

## Feature Engineering

A total of 127 numerical features are initially extracted from each traffic trace.

| Feature Group | Number of Features |
|---|---:|
| Original Traffic Statistics | 6 |
| Overall Burst Statistics | 4 |
| Direction-Specific Burst Statistics | 10 |
| First and Last Packet Directions | 60 |
| Signed Burst Lengths | 20 |
| Segment-Based Traffic Trends | 21 |
| Interarrival Time Statistics | 5 |
| Traffic Ratio | 1 |
| **Total** | **127** |

Feature selection removes four overall burst statistics:

- burst_mean
- burst_median
- burst_mode
- burst_std

The resulting 123 features are used for the full-feature experiments.

An additional timing-independent configuration removes 16 timing-dependent features: trace duration, five interarrival statistics and ten segment packet transmission rates. This results in 107 features.

## Experimental Configuration

| Parameter | Configuration |
|---|---|
| Classification Type | Supervised Multiclass Classification |
| Number of Website Classes | 100 |
| Training Split | 80% |
| Validation Split | 10% |
| Testing Split | 10% |
| Cross-Validation | Stratified 3-Fold |
| Random Seed | 42 |
| Full Features | 123 |
| Timing-Independent Features | 107 |
| Training Environment | CPU |
| Evaluation Metrics | Accuracy and Macro F1 |
| Hyperparameter Selection Metric | Macro F1 |

## Machine Learning Models

### Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees trained using bootstrap sampling and randomized feature selection.

The hyperparameters considered during optimization include:

- Number of estimators
- Maximum tree depth
- Minimum samples per leaf
- Minimum samples required for splitting
- Maximum features considered during splitting
- Split criterion

### Support Vector Machine

SVM uses a Radial Basis Function (RBF) kernel to learn nonlinear decision boundaries between website classes.

StandardScaler is integrated into the model pipeline to standardize feature values during training and cross-validation.

The hyperparameters optimized are:

- C: Controls the penalty for margin violations.
- Gamma: Controls the influence of individual training samples in the RBF kernel.

## Evaluation Metrics

**Accuracy:** Measures the proportion of correctly classified website traces.

**Macro F1:** Calculates the F1 score independently for each website class and averages the scores equally across all classes.

Macro F1 is used as the primary hyperparameter selection metric because it considers both precision and recall while assigning equal importance to each website class.

## Final Experimental Results

### Full Feature Configuration (123 Features)

| Dataset | RF Accuracy | RF Macro F1 | SVM Accuracy | SVM Macro F1 |
|---|---:|---:|---:|---:|
| Original | 91.33% | 91.22% | 84.22% | 84.22% |
| Half Duplex | 91.80% | 91.74% | 86.00% | 85.81% |
| Walkie-Talkie | 52.10% | 50.68% | 49.50% | 47.87% |

### Timing-Independent Configuration (107 Features)

| Dataset | RF Accuracy | RF Macro F1 | SVM Accuracy | SVM Macro F1 |
|---|---:|---:|---:|---:|
| Original | 90.56% | 90.43% | 83.33% | 83.33% |
| Half Duplex | 91.60% | 91.58% | 84.40% | 84.05% |
| Walkie-Talkie | 50.80% | 49.20% | 47.90% | 46.38% |

The reported Random Forest results for Walkie-Talkie include defended-specific hyperparameter optimization.

## Conclusion

The Walkie-Talkie defense substantially reduces website fingerprinting classification performance for both Random Forest and SVM.

Random Forest achieves the highest observed classification performance across all three datasets after defended-specific hyperparameter optimization. The results also demonstrate that removing timing-dependent features does not eliminate website fingerprinting capabilities, suggesting that structural traffic characteristics retain considerable identifying information.

The conclusions are limited to the evaluated datasets, engineered features, selected classifiers and closed-world experimental setting.

## Code Source and AI Usage Declaration

OpenAI ChatGPT was used to generate and assist with substantial portions of the Python implementation, including data preprocessing, feature engineering, feature selection, model training, hyperparameter optimization, debugging, experimental evaluation and documentation.

The AI-generated and AI-assisted code was executed and tested locally. The experimental results were reviewed and analyzed as part of the project.

The machine learning algorithms and supporting utilities are implemented using the Scikit-learn, NumPy and Pandas libraries.

## References

- Wang, T. and Goldberg, I. — Walkie-Talkie: An Efficient Defense Against Passive Website Fingerprinting Attacks.
- Website Fingerprinting Datasets: https://www.cs.sfu.ca/~taowang/wf/data/
- Scikit-learn Documentation: https://scikit-learn.org/
- NumPy Documentation: https://numpy.org/doc/
- Pandas Documentation: https://pandas.pydata.org/docs/
