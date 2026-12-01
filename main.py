import os
import re
import numpy as np
import pandas as pd

from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BATCH_DIR = os.path.join(BASE_DIR, "batch")


# ==========================================
# FEATURE EXTRACTION
# ==========================================

def extract_features(timestamps, directions):

    features = {}

    # ==========================================
    # 1. Original features (6)
    # ==========================================

    total_packets = len(directions)
    incoming = directions.count(-1)
    outgoing = directions.count(1)
    duration = timestamps[-1] - timestamps[0]

    signed_bursts = []
    current_direction = directions[0]
    current_length = 1

    for i in range(1, len(directions)):

        if directions[i] == current_direction:
            current_length += 1

        else:
            signed_bursts.append(
                current_direction * current_length
            )

            current_direction = directions[i]
            current_length = 1

    signed_bursts.append(
        current_direction * current_length
    )

    burst_lengths = [abs(b) for b in signed_bursts]

    features["total_packets"] = total_packets
    features["incoming"] = incoming
    features["outgoing"] = outgoing
    features["duration"] = duration
    features["bursts"] = len(burst_lengths)
    features["max_burst"] = max(burst_lengths)

    # ==========================================
    # 2. Overall burst statistics (4)
    # ==========================================

    features["burst_mean"] = np.mean(burst_lengths)

    features["burst_median"] = np.median(burst_lengths)

    features["burst_mode"] = Counter(
        burst_lengths
    ).most_common(1)[0][0]

    features["burst_std"] = np.std(burst_lengths)

    # ==========================================
    # 3. Direction-specific burst statistics (10)
    # ==========================================

    incoming_bursts = [
        abs(b) for b in signed_bursts if b < 0
    ]

    outgoing_bursts = [
        b for b in signed_bursts if b > 0
    ]

    for name, values in [
        ("incoming", incoming_bursts),
        ("outgoing", outgoing_bursts)
    ]:

        features[f"{name}_burst_count"] = len(values)

        features[f"{name}_burst_mean"] = (
            np.mean(values) if values else 0
        )

        features[f"{name}_burst_median"] = (
            np.median(values) if values else 0
        )

        features[f"{name}_burst_max"] = (
            max(values) if values else 0
        )

        features[f"{name}_burst_std"] = (
            np.std(values) if values else 0
        )

    # ==========================================
    # 4. First and last packet directions (60)
    # ==========================================

    first_packets = directions[:30]
    last_packets = directions[-30:]

    # Zero padding for short traces

    first_packets += [0] * (30 - len(first_packets))

    last_packets = (
        [0] * (30 - len(last_packets)) + last_packets
    )

    for i in range(30):

        features[f"first_packet_{i + 1}"] = (
            first_packets[i]
        )

        features[f"last_packet_{i + 1}"] = (
            last_packets[i]
        )

    # ==========================================
    # 5. First 20 signed burst lengths (20)
    # ==========================================

    first_bursts = signed_bursts[:20]

    first_bursts += [0] * (20 - len(first_bursts))

    for i in range(20):

        features[f"signed_burst_{i + 1}"] = (
            first_bursts[i]
        )

    # ==========================================
    # 6. Segment-based traffic trends (21)
    # ==========================================

    direction_segments = np.array_split(
        directions, 10
    )

    timestamp_segments = np.array_split(
        timestamps, 10
    )

    incoming_percentages = []

    for i in range(10):

        segment = direction_segments[i]
        segment_times = timestamp_segments[i]

        if len(segment) > 0:

            incoming_percentage = (
                np.sum(segment == -1) / len(segment)
            ) * 100

            segment_duration = (
                segment_times[-1] - segment_times[0]
            )

            packet_rate = (
                len(segment) / segment_duration
                if segment_duration > 0 else 0
            )

        else:

            incoming_percentage = 0
            packet_rate = 0

        features[f"segment_{i + 1}_incoming_pct"] = (
            incoming_percentage
        )

        features[f"segment_{i + 1}_packet_rate"] = (
            packet_rate
        )

        incoming_percentages.append(
            incoming_percentage
        )

    # Overall linear traffic trend

    slope = np.polyfit(
        range(1, 11),
        incoming_percentages,
        1
    )[0]

    features["overall_trend_slope"] = slope

    # ==========================================
    # 7. Interarrival time statistics (5)
    # ==========================================

    interarrival = np.diff(timestamps)

    if len(interarrival) > 0:

        features["interarrival_mean"] = (
            np.mean(interarrival)
        )

        features["interarrival_median"] = (
            np.median(interarrival)
        )

        features["interarrival_std"] = (
            np.std(interarrival)
        )

        features["interarrival_max"] = (
            np.max(interarrival)
        )

        features["interarrival_p90"] = (
            np.percentile(interarrival, 90)
        )

    else:

        features["interarrival_mean"] = 0
        features["interarrival_median"] = 0
        features["interarrival_std"] = 0
        features["interarrival_max"] = 0
        features["interarrival_p90"] = 0

    # ==========================================
    # 8. Traffic ratio (1)
    # ==========================================

    features["traffic_ratio"] = (
        incoming / outgoing if outgoing > 0 else 0
    )

    return features


# ==========================================
# READ INDIVIDUAL TRAFFIC TRACE
# ==========================================

def read_trace(filepath):

    timestamps = []
    directions = []

    with open(filepath, "r") as file:

        for line in file:

            values = line.split()

            if len(values) != 2:
                continue

            try:

                timestamp = float(values[0])
                direction = int(values[1])

            except ValueError:

                continue

            if not np.isfinite(timestamp):
                continue

            if direction not in [-1, 1]:
                continue

            timestamps.append(timestamp)
            directions.append(direction)

    return timestamps, directions


# ==========================================
# ORIGINAL DATASET PREPROCESSING
# ==========================================

def preprocess_original_dataset():

    csv_path = os.path.join(
        BASE_DIR, "features_expanded.csv"
    )

    # Reuse existing CSV

    if os.path.exists(csv_path):

        print("Loading existing expanded features...")

        return pd.read_csv(csv_path)

    data = []

    for filename in sorted(os.listdir(BATCH_DIR)):

        # Accept monitored filenames only

        match = re.fullmatch(
            r"(\d+)-(\d+)(?:\.cell)?",
            filename
        )

        if match is None:
            continue

        website = int(match.group(1))

        filepath = os.path.join(
            BATCH_DIR, filename
        )

        timestamps, directions = read_trace(filepath)

        if len(directions) == 0:
            continue

        features = extract_features(
            timestamps, directions
        )

        features["website"] = website

        data.append(features)

        if len(data) % 1000 == 0:

            print("Processed traces:", len(data))

    df = pd.DataFrame(data)

    if df.empty:
        raise ValueError("No monitored traces found.")

    df.to_csv(csv_path, index=False)

    print("Dataset Shape:", df.shape)

    print(
        "Number of Features:",
        len(df.columns) - 1
    )

    return df


# ==========================================
# ORIGINAL DATASET MODEL TRAINING
# ==========================================

def main():

    df = preprocess_original_dataset()

    # Remove the four rejected features
    # Retain the 123 selected features

    removed_features = [
        "burst_mean",
        "burst_median",
        "burst_mode",
        "burst_std"
    ]

    df = df.drop(columns=removed_features)

    X = df.drop("website", axis=1)
    y = df["website"]

    print("\nSelected Features:", X.shape[1])

    print("Website Classes:", y.nunique())

    # ==========================================
    # DATASET SPLITTING (80-10-10)
    # ==========================================

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("Training Samples:", len(X_train))
    print("Validation Samples:", len(X_val))
    print("Testing Samples:", len(X_test))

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

    model.fit(X_train, y_train)

    # ==========================================
    # VALIDATION RESULTS
    # ==========================================

    val_predictions = model.predict(X_val)

    print("\n===== VALIDATION RESULTS =====")

    print(
        "Validation Accuracy:",
        accuracy_score(y_val, val_predictions)
    )

    print(
        "Validation Macro F1:",
        f1_score(
            y_val,
            val_predictions,
            average="macro"
        )
    )

    # ==========================================
    # TEST RESULTS
    # ==========================================

    test_predictions = model.predict(X_test)

    print("\n===== FINAL TEST RESULTS =====")

    print(
        "Test Accuracy:",
        accuracy_score(y_test, test_predictions)
    )

    print(
        "Test Macro F1:",
        f1_score(
            y_test,
            test_predictions,
            average="macro"
        )
    )

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance": model.feature_importances_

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
            "feature_importance_selected.csv"
        ),
        index=False
    )


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()