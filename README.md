# Website Fingerprinting and Walkie-Talkie Defense Evaluation

## Overview

This project evaluates the effectiveness of the Walkie-Talkie defense against website fingerprinting attacks using Random Forest and Support Vector Machine (SVM).

The project involves data preprocessing, feature engineering, feature selection, hyperparameter optimization and model evaluation across Original, Half Duplex and Walkie-Talkie traffic datasets.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Datasets

The datasets can be downloaded from:

https://www.cs.sfu.ca/~taowang/wf/data/

| Dataset | Monitored Traces Used |
|---|---:|
| Original | 9,000 |
| Half Duplex | 10,000 |
| Walkie-Talkie | 10,000 |

The experiments use closed-world classification across 100 website classes.

## Installation and Setup

1. Clone or download this repository.
2. Open a terminal in the project directory.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Download and extract the datasets from the provided source.
5. Rename the extracted dataset folders as follows:

| Dataset Archive | Folder Name |
|---|---|
| knndata.zip | batch |
| walkiebatch.zip | walkiebatch_old |
| walkiebatch-defended.zip | walkiebatch-defended_old |

6. Place the dataset folders in the same directory as the Python scripts.

## How to Run

Execute the following Python scripts in order.

### 1. Data Preprocessing and Feature Engineering

```bash
python main.py
```

Processes raw network traffic and generates 127 numerical features based on packet directions, burst characteristics, segment-based trends and timing statistics. Establishes the initial Random Forest baseline using the original dataset.

### 2. Feature Selection

```bash
python feature_selection.py
```

Performs feature importance analysis, feature-group ablation and sequential backward feature selection using Random Forest on the original dataset. Reduces the feature count from 127 to 123.

### 3. Hyperparameter Tuning

```bash
python hyperparameter_tuning.py
```

Optimizes Random Forest hyperparameters on the original dataset using RandomizedSearchCV and stratified three-fold cross-validation.

### 4. Walkie-Talkie Evaluation

```bash
python walkie_talkie_evaluation.py
```

Evaluates Random Forest across Original, Half Duplex and Walkie-Talkie datasets using consistent hyperparameters. Compares full and timing-independent feature configurations and generates processed feature CSV files.

### 5. SVM Evaluation

```bash
python svm_evaluation.py
```

Evaluates an RBF-kernel SVM across all three datasets using StandardScaler and GridSearchCV. Optimizes C and gamma independently for each experimental configuration.

### 6. Defended Random Forest Tuning

```bash
python rf_defended_tuning.py
```

Performs dataset-specific Random Forest hyperparameter optimization on Walkie-Talkie defended traffic. Compares baseline and tuned models using validation and testing performance.

**Note:** Feature extraction and hyperparameter searches may take considerable time depending on available computational resources.

## Experimental Settings

- Classification type: Supervised multiclass classification
- Number of classes: 100
- Training/Validation/Testing split: 80/10/10
- Cross-validation: Stratified 3-fold
- Random seed: 42
- Evaluation metrics: Accuracy and Macro F1
- Full feature configuration: 123 features
- Timing-independent feature configuration: 107 features
- Training environment: CPU

## Final Experimental Results

| Dataset | RF Accuracy | RF Macro F1 | SVM Accuracy | SVM Macro F1 |
|---|---:|---:|---:|---:|
| Original | 91.33% | 91.22% | 84.22% | 84.22% |
| Half Duplex | 91.80% | 91.74% | 86.00% | 85.81% |
| Walkie-Talkie | 52.10% | 50.68% | 49.50% | 47.87% |

The results correspond to the 123-feature configurations, including defended-specific Random Forest optimization.

## Conclusion

Walkie-Talkie significantly reduces website fingerprinting performance for both classifiers. However, traffic volume, packet directions and burst characteristics retain substantial identifying information.

Random Forest achieved the highest observed classification performance across all three datasets after defended-specific optimization.

## Code Source and AI Usage Declaration

OpenAI ChatGPT was used to generate and assist with substantial portions of the Python implementation, including data preprocessing, feature engineering, feature selection, model training, hyperparameter optimization, debugging and evaluation.

The AI-generated and AI-assisted code was executed and tested locally, and the experimental results were reviewed and analyzed as part of the project.

## References

- Wang, T. and Goldberg, I. — Walkie-Talkie: An Efficient Defense Against Passive Website Fingerprinting Attacks.
- Dataset source: https://www.cs.sfu.ca/~taowang/wf/data/
- Scikit-learn documentation: https://scikit-learn.org/
