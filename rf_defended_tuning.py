import os
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==========================================
# LOAD EXISTING DATASETS
# ==========================================

half_duplex_df = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "half_duplex_comparison_features.csv"
    ),
    dtype={"trace_id": str}
)

defended_df = pd.read_csv(
    os.path.join(
        BASE_DIR,
        "walkie_talkie_comparison_features.csv"
    ),
    dtype={"trace_id": str}
)


# ==========================================
# MATCH TRACE IDS
# ==========================================

common_ids = set(
    half_duplex_df["trace_id"]
).intersection(
    defended_df["trace_id"]
)

half_duplex_df = half_duplex_df[
    half_duplex_df["trace_id"].isin(common_ids)
].copy()

defended_df = defended_df[
    defended_df["trace_id"].isin(common_ids)
].copy()

print("Matched Traces:", len(common_ids))
print("Website Classes:", defended_df["website"].nunique())


# ==========================================
# RECREATE IDENTICAL DATASET SPLITS
# ==========================================

train_ids, temp_ids = train_test_split(
    half_duplex_df["trace_id"],
    test_size=0.20,
    random_state=42,
    stratify=half_duplex_df["website"]
)

temp_df = half_duplex_df.set_index("trace_id").loc[
    temp_ids
].reset_index()

val_ids, test_ids = train_test_split(
    temp_df["trace_id"],
    test_size=0.50,
    random_state=42,
    stratify=temp_df["website"]
)

indexed_df = defended_df.set_index("trace_id")

train_df = indexed_df.loc[train_ids]
val_df = indexed_df.loc[val_ids]
test_df = indexed_df.loc[test_ids]

print("Training Samples:", len(train_df))
print("Validation Samples:", len(val_df))
print("Testing Samples:", len(test_df))


# ==========================================
# FEATURE SETS
# ==========================================

selected_features = [
    col for col in defended_df.columns
    if col not in ["website", "trace_id"]
]

timing_independent_features = [
    col for col in selected_features
    if col != "duration"
    and not col.startswith("interarrival_")
    and not col.endswith("_packet_rate")
]

feature_sets = {

    "Full Features": selected_features,

    "Timing Independent":
        timing_independent_features
}


# ==========================================
# CROSS-VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# ==========================================
# HYPERPARAMETER SEARCH SPACE
# ==========================================

param_grid = {

    "n_estimators": [100, 200, 300, 500],

    "max_depth": [10, 15, 25, 40, None],

    "min_samples_leaf": [1, 2, 4, 8],

    "min_samples_split": [2, 5, 10, 20],

    "max_features": ["sqrt", "log2", 0.15, 0.3],

    "criterion": ["gini", "entropy"]
}


# ==========================================
# RANDOM FOREST TUNING FUNCTION
# ==========================================

def tune_random_forest(
    experiment_name,
    feature_names
):

    X_train = train_df[feature_names]
    y_train = train_df["website"]

    X_val = val_df[feature_names]
    y_val = val_df["website"]

    X_test = test_df[feature_names]
    y_test = test_df["website"]


    # ==========================================
    # BASELINE RANDOM FOREST
    # ==========================================

    baseline_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=40,
        min_samples_leaf=1,
        min_samples_split=2,
        max_features="sqrt",
        criterion="gini",
        random_state=42,
        n_jobs=-1
    )

    baseline_model.fit(X_train, y_train)

    baseline_predictions = baseline_model.predict(
        X_val
    )

    baseline_f1 = f1_score(
        y_val,
        baseline_predictions,
        average="macro"
    )

    print("\n====================================")
    print("Experiment:", experiment_name)
    print("Features:", len(feature_names))
    print("====================================")

    print("Baseline Validation Macro F1:",
          baseline_f1)


    # ==========================================
    # RANDOMIZED HYPERPARAMETER SEARCH
    # ==========================================

    random_search = RandomizedSearchCV(

        estimator=RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),

        param_distributions=param_grid,

        n_iter=20,

        cv=cv,

        scoring="f1_macro",

        random_state=42,

        n_jobs=1,

        verbose=2,

        refit=True
    )

    print("\nStarting Randomized Search...")

    random_search.fit(X_train, y_train)

    print("\nBest Parameters:")
    print(random_search.best_params_)

    print("Best CV Macro F1:",
          random_search.best_score_)


    # ==========================================
    # VALIDATION EVALUATION
    # ==========================================

    tuned_model = random_search.best_estimator_

    val_predictions = tuned_model.predict(X_val)

    tuned_val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    tuned_val_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro"
    )

    print("\n===== TUNED VALIDATION RESULTS =====")

    print("Validation Accuracy:",
          tuned_val_accuracy)

    print("Validation Macro F1:",
          tuned_val_f1)

    print("Validation F1 Improvement:",
          tuned_val_f1 - baseline_f1)


    # ==========================================
    # SELECT BASELINE OR TUNED MODEL
    # ==========================================

    if tuned_val_f1 >= baseline_f1:

        best_model = tuned_model

        selected_model = "Tuned"

    else:

        best_model = baseline_model

        selected_model = "Baseline"

    print("\nSelected Model:", selected_model)


    # ==========================================
    # FINAL TEST EVALUATION
    # ==========================================

    final_val_predictions = best_model.predict(
        X_val
    )

    test_predictions = best_model.predict(X_test)

    val_accuracy = accuracy_score(
        y_val,
        final_val_predictions
    )

    val_f1 = f1_score(
        y_val,
        final_val_predictions,
        average="macro"
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        average="macro"
    )

    print("\n===== FINAL TEST RESULTS =====")

    print("Test Accuracy:", test_accuracy)

    print("Test Macro F1:", test_f1)


    # ==========================================
    # SAVE SEARCH RESULTS
    # ==========================================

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

    filename = (
        "rf_defended_search_"
        + experiment_name.replace(" ", "_").lower()
        + ".csv"
    )

    search_results.to_csv(
        os.path.join(BASE_DIR, filename),
        index=False
    )


    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    importance = pd.DataFrame({

        "Feature": feature_names,

        "Importance": best_model.feature_importances_

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n===== TOP 20 FEATURES =====")

    print(
        importance.head(20).to_string(index=False)
    )

    importance.to_csv(

        os.path.join(
            BASE_DIR,
            "rf_defended_importance_"
            + experiment_name.replace(" ", "_").lower()
            + ".csv"
        ),

        index=False
    )


    return {

        "Model": "Random Forest",

        "Dataset": "Walkie Talkie",

        "Experiment": experiment_name,

        "Features": len(feature_names),

        "Selected Model": selected_model,

        "Baseline Validation F1": baseline_f1,

        "Tuned Validation F1": tuned_val_f1,

        "Best CV Macro F1":
            random_search.best_score_,

        "Validation Accuracy": val_accuracy,

        "Validation Macro F1": val_f1,

        "Test Accuracy": test_accuracy,

        "Test Macro F1": test_f1,

        "Best Parameters": str(best_model.get_params())
    }


# ==========================================
# RUN BOTH EXPERIMENTS
# ==========================================

def main():

    results = []

    for experiment_name, feature_names in feature_sets.items():

        result = tune_random_forest(
            experiment_name,
            feature_names
        )

        results.append(result)

        # Save after every completed experiment

        pd.DataFrame(results).to_csv(

            os.path.join(
                BASE_DIR,
                "rf_defended_tuning_results.csv"
            ),

            index=False
        )


    # ==========================================
    # FINAL COMPARISON
    # ==========================================

    results_df = pd.DataFrame(results)

    print("\n===== FINAL RANDOM FOREST RESULTS =====")

    print(
        results_df.drop(columns=["Best Parameters"])
        .to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n===== RANDOM FOREST TUNING COMPLETED =====")


if __name__ == "__main__":
    main()