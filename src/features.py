
# Extract features from complete sensor recording windows
# Allows the Random Forest to recognize both static and motion letters
# Shared by training and live prediction

import numpy as np
import pandas as pd

from .config import (
    SENSOR_COLUMNS,
    WINDOW_SAMPLES,
    MIN_WINDOW_SAMPLES,
    NUM_SEGMENTS,
    MIN_WINDOW_DURATION,
    MAX_SAMPLE_GAP,
)


def extract_features(readings, timestamps):

    # Convert sensor readings into NumPy arrays
    data = np.asarray(readings, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    # ---------- Validate recording ----------

    # Make sure enough sensor readings were collected
    if len(data) < MIN_WINDOW_SAMPLES:
        raise ValueError("Not enough sensor readings")

    # Make sure each row contains all 25 sensor values
    if data.shape != (
        len(timestamps),
        len(SENSOR_COLUMNS),
    ):
        raise ValueError("Incorrect sensor data shape")

    # Check for invalid sensor readings
    if not np.isfinite(data).all():
        raise ValueError("Invalid sensor values")

    if not np.isfinite(timestamps).all():
        raise ValueError("Invalid timestamps")

    # Make sure readings are in chronological order
    time_gaps = np.diff(timestamps)

    if np.any(time_gaps <= 0):
        raise ValueError("Timestamps must increase")

    # Check that the recording covers enough time
    duration = timestamps[-1] - timestamps[0]

    if duration < MIN_WINDOW_DURATION:
        raise ValueError("Recording duration is too short")

    # Reject recordings with large Bluetooth data gaps
    if np.any(time_gaps > MAX_SAMPLE_GAP):
        raise ValueError("Large gap in sensor readings")

    # ---------- Quaternion orientation ----------

    # q and -q represent the same physical orientation
    # Correct sign flips so they are not interpreted as movement
    data = data.copy()

    quaternion_start = SENSOR_COLUMNS.index("qw")

    q = data[
        :, quaternion_start:quaternion_start + 4
    ]

    for i in range(1, len(q)):

        if np.dot(q[i - 1], q[i]) < 0:
            q[i] *= -1

    # Make the initial quaternion sign consistent
    first_component = np.argmax(np.abs(q[0]))

    if q[0, first_component] < 0:
        q *= -1

    # ---------- Resample sensor readings ----------

    # Bluetooth may not always deliver exactly 60 readings
    # Convert every recording to the same number of readings

    original_time = timestamps - timestamps[0]

    target_time = np.linspace(
        0,
        original_time[-1],
        WINDOW_SAMPLES,
    )

    resampled = np.column_stack([
        np.interp(
            target_time,
            original_time,
            data[:, i],
        )
        for i in range(data.shape[1])
    ])

    # ---------- Extract features ----------

    features = {}

    # Calculate features for each of the 25 sensor columns
    for i, name in enumerate(SENSOR_COLUMNS):

        signal = resampled[:, i]

        # Average sensor value throughout recording
        features[f"{name}_mean"] = np.mean(signal)

        # How much the sensor value varies
        features[f"{name}_std"] = np.std(signal)

        # Minimum and maximum sensor values
        features[f"{name}_min"] = np.min(signal)
        features[f"{name}_max"] = np.max(signal)

        # Difference between maximum and minimum
        features[f"{name}_range"] = np.ptp(signal)

        # Sensor value at beginning and end of recording
        features[f"{name}_start"] = signal[0]
        features[f"{name}_end"] = signal[-1]

        # Overall change throughout recording
        features[f"{name}_change"] = (
            signal[-1] - signal[0]
        )

        # Total amount of change throughout recording
        features[f"{name}_total_change"] = (
            np.sum(np.abs(np.diff(signal)))
        )

        # ---------- Time-ordered movement features ----------

        # Divide recording into six sections
        # Each section represents approximately half a second
        # Preserves the progression of motion letters J and Z

        segments = np.array_split(
            signal,
            NUM_SEGMENTS,
        )

        for j, segment in enumerate(segments):

            features[
                f"{name}_segment_{j}"
            ] = np.mean(segment)

    return features


def make_feature_frame(readings, timestamps):

    # Extract features from one complete recording
    features = extract_features(
        readings,
        timestamps,
    )

    # Convert features into a DataFrame for the Random Forest
    return pd.DataFrame([features])


# 60 sensor rows
# 25 values per row
# 3 sec recording
# each trial produces 25x15 = 375 features
# same calculation is performed for every letter during both training and live prediction