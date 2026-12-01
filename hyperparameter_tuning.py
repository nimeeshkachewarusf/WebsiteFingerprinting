import os
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    GridSearchCV,
    StratifiedKFold,
    cross_val_score
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(
    os.path.join(BASE_DIR, "features_selected.csv")
)

X = df.drop("website", axis=1)
y = df["website"]

# 80-10-10 split

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Number of Features:", X.shape[1])
print("Training Samples:", len(X_train))
print("Validation Samples:", len(X_val))
print("Testing Samples:", len(X_test))

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

baseline_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

baseline_scores = cross_val_score(
    baseline_model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1
)

print("\n===== BASELINE CROSS VALIDATION =====")

print("Fold Scores:", baseline_scores)
print("Mean Macro F1:", baseline_scores.mean())
print("Standard Deviation:", baseline_scores.std())

param_grid = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [15, 25, 40, None],
    "min_samples_leaf": [1, 2, 4],
    "min_samples_split": [2, 5, 10],
    "max_features": ["sqrt", "log2", 0.3, 0.5],
    "criterion": ["gini", "entropy"]
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ),
    param_distributions=param_grid,
    n_iter=30,
    cv=cv,
    scoring="f1_macro",
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True
)

print("\n===== RANDOMIZED HYPERPARAMETER SEARCH =====")

random_search.fit(X_train, y_train)

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest CV Macro F1:")
print(random_search.best_score_)

print("\nCV F1 Improvement:")
print(random_search.best_score_ - baseline_scores.mean())

best_model = random_search.best_estimator_

predictions = best_model.predict(X_val)

val_accuracy = accuracy_score(
    y_val, predictions
)

val_f1 = f1_score(
    y_val, predictions,
    average="macro"
)

print("\n===== TUNED VALIDATION RESULTS =====")

print("Validation Accuracy:", val_accuracy)
print("Validation Macro F1:", val_f1)

print("Previous Validation Macro F1:", 0.9094656862745097)

print("Validation F1 Improvement:",
      val_f1 - 0.9094656862745097)

search_results = pd.DataFrame(
    random_search.cv_results_
)

search_results = search_results.sort_values(
    by="rank_test_score"
)

columns = [
    "rank_test_score",
    "param_n_estimators",
    "param_max_depth",
    "param_min_samples_leaf",
    "param_min_samples_split",
    "param_max_features",
    "param_criterion",
    "mean_test_score",
    "std_test_score",
    "mean_fit_time"
]

print("\n===== TOP 10 CONFIGURATIONS =====")

print(
    search_results[columns]
    .head(10)
    .to_string(index=False)
)

search_results.to_csv(
    os.path.join(BASE_DIR, "hyperparameter_results.csv"),
    index=False
)