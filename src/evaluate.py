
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

from .config import MODEL_DIR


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

    return accuracy
