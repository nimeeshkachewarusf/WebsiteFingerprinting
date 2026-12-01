import os
import re
import pandas as pd

from main import extract_features, read_trace

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==========================================
# DATASET CONFIGURATION
# ==========================================

datasets = {
    "Original": "batch",
    "Half Duplex": "walkiebatch_old",
    "Walkie Talkie": "walkiebatch-defended_old"
}


# ==========================================
# LOAD SELECTED FEATURES
# ==========================================

removed_features = [
    "burst_mean",
    "burst_median",
    "burst_mode",
    "burst_std"
]

# Generate feature names using a sample trace
sample_features = extract_features(
    [0.0, 0.1, 0.2],
    [1, -1, 1]
)

selected_features = [
    col for col in sample_features
    if col not in removed_features
]

# Remove timing-dependent features

timing_independent_features = [
    col for col in selected_features
    if col != "duration"
    and not col.startswith("interarrival_")
    and not col.endswith("_packet_rate")
]

print("Full Features:", len(selected_features))

print(
    "Timing Independent Features:",
    len(timing_independent_features)
)


# ==========================================
# PREPROCESS DATASET
# ==========================================

def preprocess_dataset(dataset_name, folder_name):

    folder_path = os.path.join(
        BASE_DIR, folder_name
    )

    csv_path = os.path.join(
        BASE_DIR,
        dataset_name.replace(" ", "_").lower()
        + "_comparison_features.csv"
    )

    # Load existing CSV if available

    if os.path.exists(csv_path):

        print("\nLoading:", csv_path)

        df = pd.read_csv(
            csv_path,
            dtype={"trace_id": str}
        )

    else:

        data = []

        print("\nProcessing:", dataset_name)

        for filename in sorted(os.listdir(folder_path)):

            # Accept monitored traces only

            match = re.fullmatch(
                r"(\d+)-(\d+)(?:\.cell)?",
                filename
            )

            if match is None:
                continue

            website = int(match.group(1))
            trace_number = int(match.group(2))

            filepath = os.path.join(
                folder_path, filename
            )

            timestamps, directions = read_trace(
                filepath
            )

            if len(directions) == 0:
                continue

            features = extract_features(
                timestamps, directions
            )

            # Retain selected features only

            features = {
                col: features[col]
                for col in selected_features
            }

            features["website"] = website

            features["trace_id"] = (
                f"{website}-{trace_number}"
            )

            data.append(features)

            if len(data) % 1000 == 0:

                print(
                    "Processed traces:",
                    len(data)
                )

        df = pd.DataFrame(data)

        if df.empty:

            raise ValueError(
                f"No monitored traces found in {folder_path}"
            )

        df.to_csv(csv_path, index=False)

    if df["trace_id"].duplicated().any():

        raise ValueError(
            f"Duplicate trace IDs in {dataset_name}"
        )

    print("Dataset:", dataset_name)
    print("Total Traces:", len(df))
    print("Website Classes:", df["website"].nunique())

    return df


# ==========================================
# PREPROCESS ALL THREE DATASETS
# ==========================================

dataset_frames = {}

for dataset_name, folder_name in datasets.items():

    dataset_frames[dataset_name] = preprocess_dataset(
        dataset_name,
        folder_name
    )


# ==========================================
# DATASET SPLITTING FUNCTION
# ==========================================

def create_split(df):

    train_ids, temp_ids = train_test_split(
        df["trace_id"],
        test_size=0.20,
        random_state=42,
        stratify=df["website"]
    )

    # Preserve the order returned by train_test_split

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


# ==========================================
# MATCH WALKIE-TALKIE TRACE IDS
# ==========================================

original_df = dataset_frames["Original"]

half_duplex_df = dataset_frames["Half Duplex"]

walkie_df = dataset_frames["Walkie Talkie"]


# Identify matching traces

common_ids = set(
    half_duplex_df["trace_id"]
).intersection(
    walkie_df["trace_id"]
)

print(
    "\nCommon Walkie-Talkie Traces:",
    len(common_ids)
)

if not common_ids:

    raise ValueError(
        "No matching Walkie-Talkie trace IDs found."
    )

# Retain corresponding traces in both datasets

half_duplex_df = half_duplex_df[
    half_duplex_df["trace_id"].isin(common_ids)
].copy()

walkie_df = walkie_df[
    walkie_df["trace_id"].isin(common_ids)
].copy()

dataset_frames["Half Duplex"] = half_duplex_df

dataset_frames["Walkie Talkie"] = walkie_df


# Original dataset receives an independent split

original_split = create_split(original_df)


# Half-duplex and defended datasets share a split

walkie_split = create_split(half_duplex_df)

dataset_splits = {

    "Original": original_split,

    "Half Duplex": walkie_split,

    "Walkie Talkie": walkie_split
}


# ==========================================
# TRAINING AND EVALUATION FUNCTION
# ==========================================

def evaluate_dataset(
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


    # Separate features and labels

    X_train = train_df[feature_names]
    y_train = train_df["website"]

    X_val = val_df[feature_names]
    y_val = val_df["website"]

    X_test = test_df[feature_names]
    y_test = test_df["website"]


    # ==========================================
    # OPTIMIZED RANDOM FOREST
    # ==========================================

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=40,
        min_samples_leaf=1,
        min_samples_split=2,
        max_features="sqrt",
        criterion="gini",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining:", dataset_name)
    print("Experiment:", experiment_name)

    model.fit(X_train, y_train)


    # ==========================================
    # VALIDATION RESULTS
    # ==========================================

    val_predictions = model.predict(X_val)

    val_accuracy = accuracy_score(
        y_val,
        val_predictions
    )

    val_f1 = f1_score(
        y_val,
        val_predictions,
        average="macro"
    )


    # ==========================================
    # TEST RESULTS
    # ==========================================

    test_predictions = model.predict(X_test)

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    test_f1 = f1_score(
        y_test,
        test_predictions,
        average="macro"
    )


    # ==========================================
    # DISPLAY RESULTS
    # ==========================================

    print("\n==============================")

    print("Dataset:", dataset_name)
    print("Experiment:", experiment_name)

    print("==============================")

    print("Features:", len(feature_names))

    print("Training Samples:", len(X_train))

    print("Validation Samples:", len(X_val))

    print("Testing Samples:", len(X_test))

    print("Validation Accuracy:", val_accuracy)

    print("Validation Macro F1:", val_f1)

    print("Test Accuracy:", test_accuracy)

    print("Test Macro F1:", test_f1)


    return {

        "Dataset": dataset_name,

        "Experiment": experiment_name,

        "Features": len(feature_names),

        "Training Samples": len(X_train),

        "Validation Samples": len(X_val),

        "Testing Samples": len(X_test),

        "Validation Accuracy": val_accuracy,

        "Validation Macro F1": val_f1,

        "Test Accuracy": test_accuracy,

        "Test Macro F1": test_f1
    }


# ==========================================
# RUN ALL SIX EXPERIMENTS
# ==========================================

results = []

feature_sets = {

    "Full Features": selected_features,

    "Timing Independent": timing_independent_features
}

for experiment_name, feature_names in feature_sets.items():

    for dataset_name, df in dataset_frames.items():

        result = evaluate_dataset(
            dataset_name,
            df,
            dataset_splits[dataset_name],
            feature_names,
            experiment_name
        )

        results.append(result)


# ==========================================
# FINAL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== FINAL COMPARISON ==========\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

results_df.to_csv(
    os.path.join(
        BASE_DIR,
        "walkie_talkie_results.csv"
    ),
    index=False
)


# ==========================================
# DEFENSE EFFECTIVENESS
# ==========================================

print("\n===== DEFENSE EFFECTIVENESS =====")

defense_results = []

for experiment_name in feature_sets:

    subset = results_df[
        results_df["Experiment"] == experiment_name
    ]

    original_f1 = subset.loc[
        subset["Dataset"] == "Original",
        "Test Macro F1"
    ].iloc[0]

    half_f1 = subset.loc[
        subset["Dataset"] == "Half Duplex",
        "Test Macro F1"
    ].iloc[0]

    defended_f1 = subset.loc[
        subset["Dataset"] == "Walkie Talkie",
        "Test Macro F1"
    ].iloc[0]


    # Reduction due to padding

    absolute_reduction = half_f1 - defended_f1

    relative_reduction = (
        absolute_reduction / half_f1 * 100
        if half_f1 > 0 else float("nan")
    )

    print("\nExperiment:", experiment_name)

    print("Original F1:", original_f1)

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

        "Original F1": original_f1,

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
        "defense_effectiveness.csv"
    ),
    index=False
)

print("\n===== ALL EXPERIMENTS COMPLETED =====")
