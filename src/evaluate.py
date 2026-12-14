
# Determine how well your model identifies letters
# it hasn't previously encountered
#
# Each prediction represents one complete recording trial
# rather than one individual sensor reading

from sklearn.metrics import (
    accuracy_score,  # Calculates overall percentage correct
    classification_report,  # Gives detailed results for each letter
    confusion_matrix,  # Shows which letters get confused with each other
    ConfusionMatrixDisplay  # Turns the confusion matrix into a graph
)

import matplotlib.pyplot as plt
import numpy as np

from .config import (
    MODEL_DIR,
    FLEX_COLUMNS,
    CONTACT_COLUMNS,
    ML_IMU_COLUMNS,
    RANDOM_STATE
)


# ---------- Sensor groups ----------

# Group the calculated features according to
# which physical sensors they came from
#
# Use the processed IMU columns because the Random Forest
# now uses roll and pitch instead of quaternion orientation

SENSOR_GROUPS = {
    "Flex Sensors": FLEX_COLUMNS,
    "Contact Sensors": CONTACT_COLUMNS,
    "IMU Orientation": ML_IMU_COLUMNS[:2],
    "IMU Acceleration": ML_IMU_COLUMNS[2:5],
    "IMU Gyroscope": ML_IMU_COLUMNS[5:8]
}

# Number of times to repeat permutation importance
# Repeating the experiment reduces the effect of randomness
PERMUTATION_REPEATS = 10


# ---------- Identify features for each sensor group ----------

def get_group_features(X, sensor_names):

    # Each sensor has multiple calculated features
    # Examples: MC0_mean, MC0_std, MC0_segment_0

    # Find all features belonging to the selected sensors
    return [
        column
        for column in X.columns
        if any(
            column.startswith(f"{sensor}_")
            for sensor in sensor_names
        )
    ]


# ---------- Random Forest feature importance ----------

def evaluate_sensor_importance(model, X_test):

    # Random Forest calculates how useful each feature
    # was when creating splits in its decision trees

    feature_importances = model.feature_importances_

    # Match each feature name to its importance value
    importance_by_feature = dict(
        zip(X_test.columns, feature_importances)
    )

    group_importances = {}

    # Combine feature importance values for each sensor group
    for group_name, sensor_names in SENSOR_GROUPS.items():

        group_features = get_group_features(
            X_test,
            sensor_names
        )

        group_importances[group_name] = sum(
            importance_by_feature[feature]
            for feature in group_features
        ) * 100

    # ---------- Display results ----------

    print("\nRandom Forest Sensor Group Importance:")

    for group_name, importance in group_importances.items():

        print(f"{group_name}: {importance:.2f}%")

    # Combine the three IMU groups
    imu_importance = (
        group_importances["IMU Orientation"]
        + group_importances["IMU Acceleration"]
        + group_importances["IMU Gyroscope"]
    )

    print("\nCombined Sensor Importance:")

    print(
        f"Flex Sensors: "
        f"{group_importances['Flex Sensors']:.2f}%"
    )

    print(
        f"Contact Sensors: "
        f"{group_importances['Contact Sensors']:.2f}%"
    )

    print(f"Total IMU: {imu_importance:.2f}%")

    # ---------- Create importance graph ----------

    fig, ax = plt.subplots(figsize=(10, 6))

    colors = [
        "steelblue",
        "seagreen",
        "mediumpurple",
        "mediumpurple",
        "mediumpurple"
    ]

    bars = ax.bar(
        list(group_importances.keys()),
        list(group_importances.values()),
        color=colors
    )

    ax.set_title("Random Forest Sensor Group Importance")
    ax.set_ylabel("Feature Importance (%)")
    ax.set_ylim(0, 110)

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    plt.xticks(rotation=20, ha="right")

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "sensor_importance.png",
        bbox_inches="tight",
        dpi=200
    )

    plt.close(fig)


# ---------- Grouped permutation importance ----------

def evaluate_permutation_importance(
    model,
    X_test,
    y_test,
    baseline_accuracy
):

    # Measures how much the model depends on each sensor group
    #
    # Randomly shuffle the features of one sensor group
    # while leaving all other sensor groups unchanged
    #
    # If accuracy decreases significantly, the model
    # depends heavily on that sensor group's information

    rng = np.random.default_rng(RANDOM_STATE)

    # Evaluate individual sensor groups
    # Also evaluate all processed IMU features together
    permutation_groups = {
        **SENSOR_GROUPS,
        "Total IMU": ML_IMU_COLUMNS
    }

    mean_drops = {}
    std_drops = {}

    print("\nGrouped Permutation Importance:")

    print(
        f"Original Model Accuracy: "
        f"{baseline_accuracy * 100:.2f}%"
    )

    for group_name, sensor_names in permutation_groups.items():

        group_features = get_group_features(
            X_test,
            sensor_names
        )

        accuracy_drops = []

        # Repeat the experiment multiple times
        for _ in range(PERMUTATION_REPEATS):

            # Copy testing data so the original data
            # is not changed
            X_shuffled = X_test.copy()

            # Randomly rearrange complete trial positions
            shuffled_indices = rng.permutation(
                len(X_test)
            )

            # Shuffle all features in the selected sensor
            # group together to preserve relationships
            # between features within that sensor group
            X_shuffled.loc[:, group_features] = (
                X_test[group_features]
                .iloc[shuffled_indices]
                .to_numpy()
            )

            # Generate predictions using the shuffled data
            shuffled_predictions = model.predict(
                X_shuffled
            )

            shuffled_accuracy = accuracy_score(
                y_test,
                shuffled_predictions
            )

            # Calculate the decrease in accuracy
            # Expressed in percentage points
            accuracy_drop = (
                baseline_accuracy - shuffled_accuracy
            ) * 100

            accuracy_drops.append(accuracy_drop)

        # Average results across all repetitions
        mean_drops[group_name] = np.mean(
            accuracy_drops
        )

        std_drops[group_name] = np.std(
            accuracy_drops
        )

        print(
            f"{group_name}: "
            f"{mean_drops[group_name]:.2f} "
            f"+/- {std_drops[group_name]:.2f} "
            f"percentage points"
        )

    # ---------- Create permutation importance graph ----------

    fig, ax = plt.subplots(figsize=(11, 6))

    colors = [
        "steelblue",
        "seagreen",
        "mediumpurple",
        "mediumpurple",
        "mediumpurple",
        "purple"
    ]

    ax.bar(
        list(mean_drops.keys()),
        list(mean_drops.values()),
        yerr=list(std_drops.values()),
        capsize=5,
        color=colors
    )

    ax.axhline(
        0,
        color="black",
        linewidth=1
    )

    ax.set_title("Grouped Permutation Importance")

    ax.set_ylabel(
        "Decrease in Accuracy (Percentage Points)"
    )

    plt.xticks(rotation=20, ha="right")

    plt.tight_layout()

    plt.savefig(
        MODEL_DIR / "permutation_importance.png",
        bbox_inches="tight",
        dpi=200
    )

    plt.close(fig)


# ---------- Model evaluation ----------

# X_test = the calculated sensor features for each trial
# y_test = the letters

def evaluate_model(model, X_test, y_test):

    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

    print("Number of testing trials:", len(y_test))

    # Detailed evaluation
    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Confusion matrix = shows which letters our model
    # is confusing with other letters
    #
    # Each entry represents a complete recording trial

    labels = model.classes_

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(
        cmap="Blues",
        xticks_rotation=90,
        ax=ax
    )

    plt.title("ASL Full Glove - Trial Classification")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        MODEL_DIR / "confusion_matrix.png",
        bbox_inches="tight",
        dpi=200
    )

    plt.close(fig)

    # Evaluate how useful each sensor group was
    # during Random Forest training
    evaluate_sensor_importance(
        model,
        X_test
    )

    # Evaluate how much the trained model relies
    # on each sensor group during testing
    evaluate_permutation_importance(
        model,
        X_test,
        y_test,
        accuracy
    )

    print("\nEvaluation graphs saved to:", MODEL_DIR)

    return accuracy
