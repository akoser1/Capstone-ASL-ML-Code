
# Connects preprocessing, training, evaluation, and model-saving functions
# Uses stratified 10-fold cross-validation to evaluate the Random Forest

import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report

from src.preprocessing import load_data

from src.train import (
    create_model,
    train_model,
    save_model
)

from src.config import (
    TARGET_COLUMN,
    RANDOM_STATE
)


def main():

    print("Starting ASL ML Project")

    # Load dataset
    df = load_data()

    # Identify all calculated sensor features
    # Do not include the trial ID or letter label as features
    feature_columns = [
        column
        for column in df.columns
        if column not in ("trial_id", TARGET_COLUMN)
    ]

    # Separate the sensor features from the letter labels
    X = df[feature_columns]
    y = df[TARGET_COLUMN]

    print("\nTotal trials:", len(X))
    print("Features per trial:", len(feature_columns))

    # ---------- 10-fold cross-validation ----------

    NUM_FOLDS = 10

    # Verify that each letter contains enough trials
    if y.value_counts().min() < NUM_FOLDS:

        raise ValueError(
            "Each letter needs at least 10 trials "
            "for 10-fold cross-validation."
        )

    # Randomize the trials while maintaining
    # approximately equal letter distributions
    kfold = StratifiedKFold(
        n_splits=NUM_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Store accuracy for each fold
    fold_accuracies = []

    # Store predictions from all testing folds
    all_predictions = []
    all_actual_labels = []

    # Train and test a separate model for each fold
    for fold, (train_indices, test_indices) in enumerate(
        kfold.split(X, y),
        start=1
    ):

        print("\n" + "=" * 50)
        print(f"Fold {fold}/{NUM_FOLDS}")
        print("=" * 50)

        # Separate training and testing trials
        X_train = X.iloc[train_indices]
        X_test = X.iloc[test_indices]

        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        # Verify that recording trials do not overlap
        train_trials = set(
            df.iloc[train_indices]["trial_id"]
        )

        test_trials = set(
            df.iloc[test_indices]["trial_id"]
        )

        assert train_trials.isdisjoint(test_trials), (
            "Data leakage: training and testing trials overlap!"
        )

        print("Training trials:", len(X_train))
        print("Testing trials:", len(X_test))

        # Create a new Random Forest for each fold
        model = create_model()

        # Train Random Forest
        model = train_model(
            model,
            X_train,
            y_train
        )

        # Predict the testing letters
        predictions = model.predict(X_test)

        # Calculate accuracy for this fold
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        fold_accuracies.append(accuracy)

        # Preserve testing results
        all_predictions.extend(predictions)
        all_actual_labels.extend(y_test)

        print(f"\nFold {fold} Accuracy: {accuracy:.2%}")

    # ---------- Cross-validation results ----------

    print("\n" + "=" * 50)
    print("10-FOLD CROSS-VALIDATION RESULTS")
    print("=" * 50)

    # Display individual fold accuracies
    for fold, accuracy in enumerate(
        fold_accuracies,
        start=1
    ):

        print(f"Fold {fold:2d}: {accuracy:.2%}")

    # Calculate overall performance
    mean_accuracy = np.mean(fold_accuracies)
    std_accuracy = np.std(fold_accuracies)

    overall_accuracy = accuracy_score(
        all_actual_labels,
        all_predictions
    )

    print(f"\nMean Accuracy: {mean_accuracy:.2%}")

    print(
        f"Standard Deviation: "
        f"{std_accuracy * 100:.2f} percentage points"
    )

    print(f"Highest Accuracy: {max(fold_accuracies):.2%}")
    print(f"Lowest Accuracy: {min(fold_accuracies):.2%}")

    print(f"Overall Accuracy: {overall_accuracy:.2%}")

    # Display classification results across all folds
    print("\nClassification Report:")

    print(
        classification_report(
            all_actual_labels,
            all_predictions,
            zero_division=0
        )
    )

    # ---------- Train final Random Forest ----------

    # After evaluating the model using cross-validation,
    # train the final model using all available trials

    print("\n" + "=" * 50)
    print("TRAINING FINAL RANDOM FOREST")
    print("=" * 50)

    print("Total training trials:", len(X))

    # Create final Random Forest
    final_model = create_model()

    # Train using the complete dataset
    final_model = train_model(
        final_model,
        X,
        y
    )

    # Save trained model for live prediction
    save_model(final_model)

    print("\nMachine learning workflow completed!")


if __name__ == "__main__":
    main()
