
# Manage previously collected ASL training data
# Allows unwanted trials or collection sessions to be removed
# without manually editing the CSV file
#
# Each trial contains approximately 60 sensor readings
# Always remove complete trials rather than individual rows

import pandas as pd
import shutil

from datetime import datetime

from src.config import DATA_PATH


# ---------- Load training data ----------

def load_training_data():

    # Use the same CSV file as the collection
    # and machine learning programs

    if not DATA_PATH.exists():

        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}"
        )

    # Read values as strings to preserve original sensor data
    df = pd.read_csv(
        DATA_PATH,
        dtype=str,
        keep_default_na=False
    )

    required_columns = [
        "session",
        "trial",
        "label",
        "timestamp"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"Missing CSV column: {column}"
            )

    return df


# ---------- Identify complete trials ----------

def get_trials(df):

    # Each trial is identified by its session
    # and trial number
    #
    # Trial numbers restart whenever the
    # collection program is restarted

    trials = df[
        ["session", "trial", "label"]
    ].drop_duplicates().copy()

    # Sort trial numbers numerically
    # so trial 10 comes after trial 9

    trials["trial_number"] = pd.to_numeric(
        trials["trial"],
        errors="raise"
    )

    trials = trials.sort_values(
        ["session", "trial_number"]
    )

    return trials


# ---------- View trial counts ----------

def view_trial_counts(df):

    trials = get_trials(df)

    counts = trials["label"].value_counts()

    print("\n---------- Trial Counts ----------")

    # Display every letter, including missing letters
    for label in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["NONE"]:

        count = counts.get(label, 0)

        print(f"{label}: {count} trials")

    print(f"\nTotal trials: {len(trials)}")
    print(f"Total sensor rows: {len(df)}")


# ---------- View collection sessions ----------

def view_sessions(df):

    trials = get_trials(df)

    sessions = sorted(
        trials["session"].unique()
    )

    print("\n---------- Collection Sessions ----------")

    for i, session in enumerate(sessions, start=1):

        session_trials = trials[
            trials["session"] == session
        ]

        counts = (
            session_trials["label"]
            .value_counts()
            .sort_index()
        )

        print(f"\nSession {i}: {session}")

        print(
            f"Total trials: {len(session_trials)}"
        )

        print(
            "Letters: "
            + ", ".join(
                f"{label}: {count}"
                for label, count in counts.items()
            )
        )

    return sessions


# ---------- Select a collection session ----------

def select_session(df):

    sessions = view_sessions(df)

    if not sessions:

        print("No collection sessions found.")
        return None

    choice = input(
        "\nEnter session number: "
    ).strip()

    if not choice.isdigit():

        print("Invalid session number.")
        return None

    index = int(choice) - 1

    if index < 0 or index >= len(sessions):

        print("Invalid session number.")
        return None

    return sessions[index]


# ---------- Backup training data ----------

def backup_data():

    # Create a backup before deleting any data
    # Use the date and time to prevent overwriting
    # previous backups

    backup_folder = DATA_PATH.parent / "data_backups"

    backup_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    backup_path = backup_folder / (
        f"{DATA_PATH.stem}_backup_{timestamp}.csv"
    )

    shutil.copy2(
        DATA_PATH,
        backup_path
    )

    print(f"\nBackup saved to:\n{backup_path}")


# ---------- Confirm and remove data ----------

def remove_data(df, mask):

    removed_rows = df.loc[mask]

    removed_trials = get_trials(removed_rows)

    if removed_rows.empty:

        print("\nNo matching trials found.")
        return df

    remaining_df = df.loc[~mask].copy()

    print("\n---------- Removal Summary ----------")

    print(
        f"Trials to remove: {len(removed_trials)}"
    )

    print(
        f"Sensor rows to remove: {len(removed_rows)}"
    )

    print("\nLetters being removed:")

    counts = (
        removed_trials["label"]
        .value_counts()
        .sort_index()
    )

    for label, count in counts.items():

        print(f"{label}: {count} trials")

    print(
        f"\nRemaining trials: "
        f"{len(get_trials(remaining_df))}"
    )

    # Prevent accidentally deleting the entire dataset

    if remaining_df.empty:

        print("\nWARNING: This removes all training data.")

        confirmation = input(
            "Type DELETE ALL to confirm: "
        ).strip()

        if confirmation != "DELETE ALL":

            print("Removal cancelled.")
            return df

    else:

        confirmation = input(
            "\nConfirm removal (Y/N): "
        ).strip().upper()

        if confirmation != "Y":

            print("Removal cancelled.")
            return df

    # Save the original data before making changes

    backup_data()

    # Write the updated CSV to a temporary file first
    # Prevents leaving an incomplete CSV if writing fails

    temporary_path = DATA_PATH.with_suffix(".tmp")

    remaining_df.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(DATA_PATH)

    print("\nSelected trials successfully removed.")

    print(
        "Run python main.py to retrain your model."
    )

    return remaining_df


# ---------- Remove an entire session ----------

def remove_session(df):

    # Removes every letter recorded during
    # one run of the data collection program

    session = select_session(df)

    if session is None:

        return df

    print(f"\nSelected session: {session}")

    mask = df["session"] == session

    return remove_data(df, mask)


# ---------- Remove one specific trial ----------

def remove_specific_trial(df):

    # A trial number must be paired with its session
    # because trial numbers restart in each session

    session = select_session(df)

    if session is None:

        return df

    trials = get_trials(df)

    session_trials = trials[
        trials["session"] == session
    ]

    print("\n---------- Available Trials ----------")

    for _, row in session_trials.iterrows():

        print(
            f"Trial {row['trial']}: {row['label']}"
        )

    trial = input(
        "\nEnter trial number to remove: "
    ).strip()

    mask = (
        (df["session"] == session)
        & (df["trial"] == trial)
    )

    return remove_data(df, mask)


# ---------- Remove recent trials of every letter ----------

def remove_recent_trials(df):

    # Useful if additional trials were collected
    # during the same session as earlier trials
    #
    # Example:
    # Remove the latest 5 trials of every letter
    # while keeping earlier recordings

    choice = input(
        "\nHow many recent trials per letter "
        "should be removed? "
    ).strip()

    if not choice.isdigit() or int(choice) <= 0:

        print("Enter a positive whole number.")
        return df

    number = int(choice)

    trials = get_trials(df)

    include_none = input(
        "Also remove recent NONE trials? (Y/N): "
    ).strip().upper()

    if include_none not in ("Y", "N"):

        print("Invalid choice. Removal cancelled.")
        return df

    labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    if include_none == "Y":

        labels.append("NONE")

    # Start with no rows selected for removal

    mask = pd.Series(
        False,
        index=df.index
    )

    for label in labels:

        letter_trials = trials[
            trials["label"] == label
        ]

        if letter_trials.empty:

            continue

        # Prevent removing more trials than intended
        # if a letter has fewer recordings

        if len(letter_trials) < number:

            print(
                f"Skipping {label}: only "
                f"{len(letter_trials)} trials available."
            )

            continue

        # Select the most recently collected trials

        recent_trials = letter_trials.tail(number)

        for _, row in recent_trials.iterrows():

            mask |= (
                (df["session"] == row["session"])
                & (df["trial"] == row["trial"])
            )

    return remove_data(df, mask)


# ---------- Main menu ----------

def main():

    df = load_training_data()

    print("\nASL Training Data Manager")

    print(f"\nDataset: {DATA_PATH}")

    while True:

        print("\n---------- Main Menu ----------")

        print("1. View trial counts for each letter")
        print("2. View collection sessions")
        print("3. Remove an entire session")
        print("4. Remove a specific trial")
        print("5. Remove recent trials of every letter")
        print("6. Exit")

        choice = input(
            "\nSelect an option: "
        ).strip()

        if choice == "1":

            view_trial_counts(df)

        elif choice == "2":

            view_sessions(df)

        elif choice == "3":

            df = remove_session(df)

        elif choice == "4":

            df = remove_specific_trial(df)

        elif choice == "5":

            df = remove_recent_trials(df)

        elif choice == "6":

            print("\nData management complete.")
            break

        else:

            print("Invalid option. Try again.")


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nData management stopped.")

    except (FileNotFoundError, ValueError, OSError) as error:

        print(f"\nError: {error}")
