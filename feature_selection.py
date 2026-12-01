import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(
    os.path.join(BASE_DIR, "features_expanded.csv")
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

feature_groups = {

    "Packet Directions": [
        col for col in X.columns
        if col.startswith("first_packet_")
        or col.startswith("last_packet_")
    ],

    "Signed Bursts": [
        col for col in X.columns
        if col.startswith("signed_burst_")
    ],

    "Segment Trends": [
        col for col in X.columns
        if col.startswith("segment_")
        or col == "overall_trend_slope"
    ],

    "Direction Specific Bursts": [
        col for col in X.columns
        if col.startswith("incoming_burst_")
        or col.startswith("outgoing_burst_")
    ],

    "Overall Burst Statistics": [
        "burst_mean",
        "burst_median",
        "burst_mode",
        "burst_std"
    ],

    "Interarrival Statistics": [
        col for col in X.columns
        if col.startswith("interarrival_")
    ],

    "Traffic Ratio": [
        "traffic_ratio"
    ]
}

for name, columns in feature_groups.items():
    print(name, ":", len(columns), "features")

def evaluate_model(selected_features):

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train[selected_features],
        y_train
    )

    predictions = model.predict(
        X_val[selected_features]
    )

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    return accuracy, macro_f1

results = []

all_features = X.columns.tolist()

baseline_accuracy, baseline_f1 = evaluate_model(
    all_features
)

results.append({
    "Experiment": "All Features",
    "Features": len(all_features),
    "Accuracy": baseline_accuracy,
    "Macro F1": baseline_f1,
    "F1 Change": 0
})

print("\nAll Features")
print("Accuracy:", baseline_accuracy)
print("Macro F1:", baseline_f1)

for group_name, group_features in feature_groups.items():

    print("\nRemoving:", group_name)

    selected_features = [
        col for col in all_features
        if col not in group_features
    ]

    accuracy, macro_f1 = evaluate_model(
        selected_features
    )

    f1_change = macro_f1 - baseline_f1

    results.append({
        "Experiment": "Without " + group_name,
        "Features": len(selected_features),
        "Accuracy": accuracy,
        "Macro F1": macro_f1,
        "F1 Change": f1_change
    })

    print("Features Remaining:", len(selected_features))
    print("Accuracy:", accuracy)
    print("Macro F1:", macro_f1)
    print("F1 Change:", f1_change)

    results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Macro F1",
    ascending=False
)

print("\n========== ABLATION STUDY RESULTS ==========\n")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

results_df.to_csv(
    os.path.join(BASE_DIR, "ablation_results.csv"),
    index=False
)

# Sequential Backward Feature Selection

selected_features = all_features.copy()
remaining_groups = feature_groups.copy()

current_f1 = baseline_f1
current_accuracy = baseline_accuracy

removed_groups = []

print("\n===== SEQUENTIAL FEATURE SELECTION =====")

while remaining_groups:

    best_group = None
    best_f1 = current_f1
    best_accuracy = current_accuracy
    best_features = selected_features.copy()

    for group_name, group_features in remaining_groups.items():

        candidate_features = [
            col for col in selected_features
            if col not in group_features
        ]

        accuracy, macro_f1 = evaluate_model(
            candidate_features
        )

        print(
            f"Removing {group_name}: "
            f"F1 = {macro_f1:.6f}"
        )

        if macro_f1 > best_f1:

            best_group = group_name
            best_f1 = macro_f1
            best_accuracy = accuracy
            best_features = candidate_features

    # Stop if no removal improves F1
    if best_group is None:
        break

    selected_features = best_features
    current_f1 = best_f1
    current_accuracy = best_accuracy

    removed_groups.append(best_group)
    del remaining_groups[best_group]

    print("\nRemoved:", best_group)
    print("Remaining Features:", len(selected_features))
    print("New Macro F1:", current_f1)
    print()

    print("\n===== FINAL FEATURE SELECTION RESULTS =====")

print("Original Features:", len(all_features))
print("Selected Features:", len(selected_features))

print("\nRemoved Groups:")
for group in removed_groups:
    print(group)

print("\nRetained Groups:")
for group in remaining_groups:
    print(group)

print("\nValidation Accuracy:", current_accuracy)
print("Validation Macro F1:", current_f1)

print("Original Macro F1:", baseline_f1)
print("F1 Improvement:", current_f1 - baseline_f1)

# Save selected feature dataset
selected_df = df[selected_features + ["website"]]

selected_df.to_csv(
    os.path.join(BASE_DIR, "features_selected.csv"),
    index=False
)