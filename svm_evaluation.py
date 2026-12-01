import os
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==========================================
# LOAD EXISTING DATASETS
# ==========================================

datasets = {
    "Original": "original_comparison_features.csv",
    "Half Duplex": "half_duplex_comparison_features.csv",
    "Walkie Talkie": "walkie_talkie_comparison_features.csv"
}

dataset_frames = {}

for name, filename in datasets.items():

    df = pd.read_csv(
        os.path.join(BASE_DIR, filename),
        dtype={"trace_id": str}
    )

    dataset_frames[name] = df

    print("\nDataset:", name)
    print("Total Traces:", len(df))
    print("Website Classes:", df["website"].nunique())


# ==========================================
# SELECT FEATURES
# ==========================================

selected_features = [
    col for col in dataset_frames["Original"].columns
    if col not in ["website", "trace_id"]
]

timing_independent_features = [
    col for col in selected_features
    if col != "duration"
    and not col.startswith("interarrival_")
    and not col.endswith("_packet_rate")
]

print("\nFull Features:", len(selected_features))

print(
    "Timing Independent Features:",
    len(timing_independent_features)
)


# ==========================================
# MATCH WALKIE-TALKIE TRACE IDS
# ==========================================

half_duplex_df = dataset_frames["Half Duplex"]
walkie_df = dataset_frames["Walkie Talkie"]

common_ids = set(
    half_duplex_df["trace_id"]
).intersection(
    walkie_df["trace_id"]
)

half_duplex_df = half_duplex_df[
    half_duplex_df["trace_id"].isin(common_ids)
].copy()

walkie_df = walkie_df[
    walkie_df["trace_id"].isin(common_ids)
].copy()

dataset_frames["Half Duplex"] = half_duplex_df
dataset_frames["Walkie Talkie"] = walkie_df

print("\nCommon Walkie-Talkie Traces:", len(common_ids))


# ==========================================
# DATASET SPLITTING (80-10-10)
# ==========================================

def create_split(df):

    train_ids, temp_ids = train_test_split(
        df["trace_id"],
        test_size=0.20,
        random_state=42,
        stratify=df["website"]
    )

    temp_df = df.set_index("trace_id").loc[
        temp_ids
    ].reset_index()

    val_ids, test_ids = train_test_split(
        temp_df["trace_id"],
        test_size=0.50,
        random_state=42,
        stratify=temp_df["website"]
    )

    return (
        train_ids.tolist(),
        val_ids.tolist(),
        test_ids.tolist()
    )


original_split = create_split(
    dataset_frames["Original"]
)

walkie_split = create_split(
    dataset_frames["Half Duplex"]
)

dataset_splits = {
    "Original": original_split,
    "Half Duplex": walkie_split,
    "Walkie Talkie": walkie_split
}


# ==========================================
# CROSS-VALIDATION SETTINGS
# ==========================================

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)


# ==========================================
# SVM HYPERPARAMETER GRID
# ==========================================

param_grid = {

    "svm__C": [0.1, 1, 10, 100],

    "svm__gamma": ["scale", 0.001, 0.01, 0.1],

    "svm__kernel": ["rbf"]
}


# ==========================================
# SVM TRAINING AND EVALUATION
# ==========================================

def evaluate_svm(
    dataset_name,
    df,
    split,
    feature_names,
    experiment_name
):

    train_ids, val_ids, test_ids = split

    indexed_df = df.set_index("trace_id")

    train_df = indexed_df.loc[train_ids]
    val_df = indexed_df.loc[val_ids]
    test_df = indexed_df.loc[test_ids]

    X_train = train_df[feature_names]
    y_train = train_df["website"]

    X_val = val_df[feature_names]
    y_val = val_df["website"]

    X_test = test_df[feature_names]
    y_test = test_df["website"]


    # ==========================================
    # FEATURE SCALING AND SVM PIPELINE
    # ==========================================

    pipeline = Pipeline([

        ("scaler", StandardScaler()),

        ("svm", SVC(
            cache_size=512,
            random_state=42
        ))
    ])


    # ==========================================
    # HYPERPARAMETER GRID SEARCH
    # ==========================================

    grid_search = GridSearchCV(

        estimator=pipeline,

        param_grid=param_grid,

        cv=cv,

        scoring="f1_macro",

        n_jobs=2,

        verbose=2,

        refit=True
    )

    print("\n==============================")
    print("Dataset:", dataset_name)
    print("Experiment:", experiment_name)
    print("==============================")

    print("Features:", len(feature_names))
    print("Training Samples:", len(X_train))
    print("Validation Samples:", len(X_val))
    print("Testing Samples:", len(X_test))

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print(
        "Best CV Macro F1:",
        grid_search.best_score_
    )


    # ==========================================
    # VALIDATION RESULTS
    # ==========================================

    val_predictions = best_model.predict(X_val)

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    val_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro"
    )

    print("\nValidation Accuracy:", val_accuracy)
    print("Validation Macro F1:", val_f1)


    # ==========================================
    # TEST RESULTS
    # ==========================================

    test_predictions = best_model.predict(X_test)

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        average="macro"
    )

    print("\nTest Accuracy:", test_accuracy)
    print("Test Macro F1:", test_f1)


    # ==========================================
    # SAVE GRID SEARCH RESULTS
    # ==========================================

    search_results = pd.DataFrame(
        grid_search.cv_results_
    )

    search_results = search_results.sort_values(
        by="rank_test_score"
    )

    filename = (
        "svm_search_"
        + dataset_name.replace(" ", "_").lower()
        + "_"
        + experiment_name.replace(" ", "_").lower()
        + ".csv"
    )

    search_results.to_csv(
        os.path.join(BASE_DIR, filename),
        index=False
    )


    return {

        "Model": "SVM",

        "Dataset": dataset_name,

        "Experiment": experiment_name,

        "Features": len(feature_names),

        "Training Samples": len(X_train),

        "Validation Samples": len(X_val),

        "Testing Samples": len(X_test),

        "Best C": grid_search.best_params_["svm__C"],

        "Best Gamma": grid_search.best_params_["svm__gamma"],

        "Best CV Macro F1": grid_search.best_score_,

        "Validation Accuracy": val_accuracy,

        "Validation Macro F1": val_f1,

        "Test Accuracy": test_accuracy,

        "Test Macro F1": test_f1
    }


# ==========================================
# RUN ALL SIX SVM EXPERIMENTS
# ==========================================

def main():

    results = []

    feature_sets = {

        "Full Features": selected_features,

        "Timing Independent":
            timing_independent_features
    }

    for experiment_name, feature_names in feature_sets.items():

        for dataset_name, df in dataset_frames.items():

            result = evaluate_svm(

                dataset_name,

                df,

                dataset_splits[dataset_name],

                feature_names,

                experiment_name
            )

            results.append(result)

            # Save after every completed experiment

            pd.DataFrame(results).to_csv(
                os.path.join(
                    BASE_DIR,
                    "svm_results.csv"
                ),
                index=False
            )


    # ==========================================
    # FINAL SVM RESULTS
    # ==========================================

    results_df = pd.DataFrame(results)

    print("\n========== FINAL SVM RESULTS ==========\n")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )


    # ==========================================
    # DEFENSE EFFECTIVENESS
    # ==========================================

    print("\n===== SVM DEFENSE EFFECTIVENESS =====")

    defense_results = []

    for experiment_name in feature_sets:

        subset = results_df[
            results_df["Experiment"] == experiment_name
        ]

        half_f1 = subset.loc[
            subset["Dataset"] == "Half Duplex",
            "Test Macro F1"
        ].iloc[0]

        defended_f1 = subset.loc[
            subset["Dataset"] == "Walkie Talkie",
            "Test Macro F1"
        ].iloc[0]

        absolute_reduction = half_f1 - defended_f1

        relative_reduction = (
            absolute_reduction / half_f1 * 100
            if half_f1 > 0 else float("nan")
        )

        print("\nExperiment:", experiment_name)

        print("Half Duplex F1:", half_f1)

        print("Walkie Talkie F1:", defended_f1)

        print(
            "Absolute F1 Reduction:",
            absolute_reduction * 100,
            "percentage points"
        )

        print(
            "Relative F1 Reduction:",
            relative_reduction,
            "%"
        )

        defense_results.append({

            "Experiment": experiment_name,

            "Half Duplex F1": half_f1,

            "Walkie Talkie F1": defended_f1,

            "Absolute F1 Reduction (pp)":
                absolute_reduction * 100,

            "Relative F1 Reduction (%)":
                relative_reduction
        })

    pd.DataFrame(defense_results).to_csv(
        os.path.join(
            BASE_DIR,
            "svm_defense_effectiveness.csv"
        ),
        index=False
    )

    print("\n===== ALL SVM EXPERIMENTS COMPLETED =====")


if __name__ == "__main__":
    main()