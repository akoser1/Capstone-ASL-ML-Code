# Load the CSV
# Separate the sensor readings from the letter labels
# Convert complete recording trials into feature vectors
# Split the data into training and testing sets
# Keep entire recording trials together


import pandas as pd
import numpy as np

from .config import (
    DATA_PATH,
    SENSOR_COLUMNS,
    TARGET_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    MIN_WINDOW_SAMPLES,
    VALID_LABELS,
)

from .features import extract_features


def load_data():

    df = pd.read_csv(DATA_PATH)

    # Verify that all required columns exist
    required_columns = [
        "session",
        "trial",
        "label",
        "timestamp",
    ] + SENSOR_COLUMNS

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    # Identify independent recording attempts
    df["trial_id"] = (
        df["session"].astype(str)
        + "_"
        + df["trial"].astype(str)
    )

    df["label"] = (
        df["label"].str.strip().str.upper()
    )

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    print("\nLetter distribution (raw sensor rows):")
    print(df[TARGET_COLUMN].value_counts())

    # ---------- Extract features from each trial ----------

    trial_features = []

    # Each trial contains approximately 60 sensor readings
    # Process each complete recording separately

    for trial_id, group in df.groupby("trial_id"):

        # Make sure sensor readings are in chronological order
        group = group.sort_values("timestamp")

        # Skip incomplete recordings
        if len(group) < MIN_WINDOW_SAMPLES:

            print(
                f"Skipping incomplete trial {trial_id}"
            )

            continue

        # Verify that each trial contains only one letter
        if group[TARGET_COLUMN].nunique() != 1:

            raise ValueError(
                f"Multiple labels in trial {trial_id}"
            )

        label = group[TARGET_COLUMN].iloc[0]

        # Skip NONE trials when training only on ASL letters
        # Keep the original recordings in the CSV file
        if label == "NONE" and label not in VALID_LABELS:
            continue

        # Verify that the trial contains a valid label
        if label not in VALID_LABELS:

            raise ValueError(
                f"Invalid label in trial {trial_id}: {label}"
            )

        # Separate sensor readings and timestamps
        readings = group[SENSOR_COLUMNS].to_numpy()

        timestamps = group["timestamp"].to_numpy()

        # Convert complete recording into feature vector
        try:

            features = extract_features(
                readings,
                timestamps,
            )

        except ValueError as error:

            print(
                f"Skipping trial {trial_id}: {error}"
            )

            continue

        # Preserve the recording trial and letter label
        features["trial_id"] = trial_id
        features[TARGET_COLUMN] = label

        trial_features.append(features)

    if not trial_features:

        raise ValueError(
            "No valid recording trials found."
        )

    # Each row now represents one complete recording trial
    feature_df = pd.DataFrame(trial_features)

    print("\nIndependent recording trials:")
    print(
        feature_df[TARGET_COLUMN]
        .value_counts()
        .sort_index()
    )

    print("\nTotal trials:", len(feature_df))

    # Identify letters that have not been collected yet
    missing_labels = sorted(
        set(VALID_LABELS)
        - set(feature_df[TARGET_COLUMN].unique())
    )

    if missing_labels:

        print(
            "\nWARNING: No recordings for:",
            missing_labels,
        )

        print(
            "The model will only recognize "
            "the labels that have been collected."
        )

    return feature_df


def split_data(df):

    rng = np.random.default_rng(RANDOM_STATE)

    train_indices = []
    test_indices = []

    # Split recording trials separately for each letter.
    for letter in sorted(df[TARGET_COLUMN].unique()):

        letter_df = df[df[TARGET_COLUMN] == letter]

        # Get independent recording attempts.
        trials = letter_df["trial_id"].unique()

        if len(trials) < 2:

            raise ValueError(
                f"Letter {letter} needs at least 2 trials."
            )

        # Randomize trial order.
        trials = rng.permutation(trials)

        # Approximately 20% of trials for testing.
        n_test = max(
            1,
            int(np.ceil(len(trials) * TEST_SIZE))
        )

        # Make sure at least one trial remains for training
        n_test = min(n_test, len(trials) - 1)

        test_trials = trials[:n_test]
        train_trials = trials[n_test:]

        train_rows = letter_df[
            letter_df["trial_id"].isin(train_trials)
        ].index

        test_rows = letter_df[
            letter_df["trial_id"].isin(test_trials)
        ].index

        train_indices.extend(train_rows)
        test_indices.extend(test_rows)

    # Identify all calculated sensor features
    # Do not include the trial ID or letter label as features
    feature_columns = [
        column
        for column in df.columns
        if column not in ("trial_id", TARGET_COLUMN)
    ]

    # Separate the sensor features from the letter labels
    X_train = df.loc[train_indices, feature_columns]
    X_test = df.loc[test_indices, feature_columns]

    y_train = df.loc[train_indices, TARGET_COLUMN]
    y_test = df.loc[test_indices, TARGET_COLUMN]

    # Verify that recording trials do not overlap.
    train_trials = set(
        df.loc[train_indices, "trial_id"]
    )

    test_trials = set(
        df.loc[test_indices, "trial_id"]
    )

    assert train_trials.isdisjoint(test_trials), (
        "Data leakage: training and testing trials overlap!"
    )

    print("\nTraining trials:", len(X_train))
    print("Testing trials:", len(X_test))

    print("\nFeatures per trial:", len(feature_columns))

    print("\nTraining letters:")
    print(y_train.value_counts().sort_index())

    print("\nTesting letters:")
    print(y_test.value_counts().sort_index())

    return X_train, X_test, y_train, y_test