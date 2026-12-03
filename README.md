# Website Fingerprinting and Walkie-Talkie Defense Evaluation

## Project Overview

This project evaluates the effectiveness of the Walkie-Talkie defense against machine learning-based website fingerprinting attacks using Random Forest and Support Vector Machine (SVM).

The project includes data preprocessing, feature engineering, feature selection, hyperparameter optimization, model evaluation and traffic ambiguity analysis across three network traffic datasets.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Datasets

The datasets are publicly available at:

https://www.cs.sfu.ca/~taowang/wf/data/

| Dataset | Monitored Traces | Traces Used |
|---|---:|---:|
| Original | 9,000 | 9,000 |
| Half Duplex | 11,760 | 10,000 |
| Walkie-Talkie | 10,000 | 10,000 |

The project uses closed-world classification across 100 website classes. Common trace IDs are selected between the Half Duplex and Walkie-Talkie datasets to improve experimental comparability.

## Installation and Setup

1. Clone or download this GitHub repository.
2. Open a terminal in the project directory.
3. Install the required Python libraries:

```bash
pip install -r requirements.txt
```

4. Download and extract the following datasets from the dataset source:

| Download | Required Folder Name |
|---|---|
| knndata.zip | batch |
| walkiebatch.zip | walkiebatch_old |
| walkiebatch-defended.zip | walkiebatch-defended_old |

5. Place these three extracted dataset folders in the same directory as the Python scripts. Ensure the traffic trace files are directly accessible within their respective dataset folders.

## How to Run

Execute the following scripts in order from the project directory.

### Step 1: Data Preprocessing and Feature Engineering

```bash
python main.py
```

Processes raw traffic traces and generates 127 numerical features, including packet statistics, burst characteristics, packet directions, segment-based trends and interarrival statistics.

### Step 2: Feature Selection

```bash
python feature_selection.py
```

Uses Random Forest on the original dataset to perform feature importance analysis, group ablation and sequential backward feature selection. Reduces the feature count from 127 to 123.

### Step 3: Random Forest Hyperparameter Tuning

```bash
python hyperparameter_tuning.py
```

Optimizes Random Forest on the original dataset using RandomizedSearchCV and stratified three-fold cross-validation.

### Step 4: Walkie-Talkie Defense Evaluation

```bash
python walkie_talkie_evaluation.py
```

Evaluates Random Forest across the Original, Half Duplex and Walkie-Talkie datasets. Compares 123 full features against 107 timing-independent features and generates processed feature CSV files.

### Step 5: SVM Evaluation

```bash
python svm_evaluation.py
```

Trains an RBF-kernel SVM using StandardScaler and GridSearchCV across all three datasets. Optimizes C and gamma for both feature configurations.

### Step 6: Defended Random Forest Optimization

```bash
python rf_defended_tuning.py
```

Performs additional Random Forest hyperparameter optimization specifically on Walkie-Talkie defended traffic using RandomizedSearchCV.

### Step 7: Data Leakage Analysis

```bash
python leakage_analysis.py
```

Examines duplicate feature vectors and potential overlap between dataset partitions.

### Step 8: Data Integrity Analysis

```bash
python data_integrity.py
```

Checks raw traffic data for invalid values, duplicate traces and cross-class traffic ambiguity using SHA-256 hashing. Also analyzes packet-count differences between matched half-duplex and defended traces.

### Step 9: Confusion Matrix Analysis

```bash
python confusion_matrix_analysis.py
```

Evaluates the selected Random Forest and SVM configurations across all three datasets and generates confusion matrices, classification reports and individual predictions.

### Step 10: Results Visualization

```bash
python visualizations.py
```

Generates graphs comparing model performance, feature engineering, hyperparameter optimization, defense effectiveness and traffic ambiguity.

Note: Feature extraction and hyperparameter optimization may take considerable time depending on available computational resources. Previously generated feature CSV files can be reused by the evaluation scripts.

## Experimental Configuration

- Classification: Supervised multiclass classification
- Website classes: 100
- Training/Validation/Testing split: 80/10/10
- Cross-validation: Stratified 3-fold
- Random seed: 42
- Evaluation metrics: Accuracy and Macro F1
- Full feature configuration: 123 features
- Timing-independent configuration: 107 features
- Training environment: CPU

## Final Experimental Results

| Dataset | RF Accuracy | RF Macro F1 | SVM Accuracy | SVM Macro F1 |
|---|---:|---:|---:|---:|
| Original | 91.33% | 91.22% | 84.22% | 84.22% |
| Half Duplex | 91.80% | 91.74% | 86.00% | 85.81% |
| Walkie-Talkie | 52.10% | 50.68% | 49.50% | 47.87% |

The reported results use the 123-feature configuration and include defended-specific hyperparameter optimization.

## Conclusion

Walkie-Talkie significantly reduces website fingerprinting performance for both classifiers. However, structural traffic characteristics retain identifying information even when timing-dependent features are removed.

Random Forest achieved the highest observed classification performance across all three datasets after defended-specific hyperparameter optimization.

## Code Source and AI Usage Declaration

Generative AI (OpenAI ChatGPT) was used to assist with code generation, implementation, debugging, feature engineering, hyperparameter optimization, experimental analysis and documentation throughout this project.

The generated and AI-assisted code was executed and tested locally, and experimental results were reviewed and analyzed as part of the project.

The machine learning models are implemented using the Scikit-learn library.

## References

- Wang, T. and Goldberg, I. Walkie-Talkie: An Efficient Defense Against Passive Website Fingerprinting Attacks.
- Website Fingerprinting Datasets: https://www.cs.sfu.ca/~taowang/wf/data/
- Scikit-learn Documentation: https://scikit-learn.org/
