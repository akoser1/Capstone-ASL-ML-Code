
# Extract features from complete sensor recording windows
# Allows the Random Forest to recognize both static and motion letters
# Shared by training and live prediction

import numpy as np
import pandas as pd

from .config import (
    SENSOR_COLUMNS,
    ML_SENSOR_COLUMNS,
    WINDOW_SAMPLES,
    MIN_WINDOW_SAMPLES,
    NUM_SEGMENTS,
    MIN_WINDOW_DURATION,
    MAX_SAMPLE_GAP,
)


# ---------- Quaternion conversion ----------

def quaternion_to_roll_pitch(qw, qx, qy, qz):

    # Normalize the quaternion so its magnitude equals 1
    # Prevents small measurement errors from affecting conversion

    norm = np.sqrt(
        qw**2 + qx**2 + qy**2 + qz**2
    )

    # Reject invalid quaternion readings
    if np.any(norm < 1e-8):
        raise ValueError("Invalid quaternion")

    qw = qw / norm
    qx = qx / norm
    qy = qy / norm
    qz = qz / norm

    # Roll (rotation around X)
    roll = np.arctan2(
        2 * (qw * qx + qy * qz),
        1 - 2 * (qx**2 + qy**2)
    )

    # Pitch (rotation around Y)
    pitch = np.arcsin(
        np.clip(
            2 * (qw * qy - qz * qx),
            -1.0,
            1.0
        )
    )

    # Return roll and pitch in radians
    # Do not calculate yaw because absolute heading
    # should not determine which letter is being signed

    return roll, pitch


def extract_features(readings, timestamps):

    # Convert sensor readings into NumPy arrays
    data = np.asarray(readings, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    # ---------- Validate recording ----------

    # Make sure enough sensor readings were collected
    if len(data) < MIN_WINDOW_SAMPLES:
        raise ValueError("Not enough sensor readings")

    # Make sure each row contains all 26 raw sensor values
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
    # Converting to roll and pitch automatically removes
    # the effect of quaternion sign flips

    quaternion_start = SENSOR_COLUMNS.index("qw")

    # Extract the four quaternion orientation values
    qw = data[:, quaternion_start]
    qx = data[:, quaternion_start + 1]
    qy = data[:, quaternion_start + 2]
    qz = data[:, quaternion_start + 3]

    # Convert quaternion orientation into roll and pitch
    # Removes absolute yaw while preserving hand tilt

    roll, pitch = quaternion_to_roll_pitch(
        qw,
        qx,
        qy,
        qz
    )

    # Prevent sudden roll angle jumps within a recording
    # For example, moving from +179 to -179 degrees
    # should represent a small movement rather than
    # a nearly complete rotation

    roll = np.unwrap(roll)

    # Replace the four quaternion columns with roll and pitch
    # Keep all flex, contact, acceleration and gyroscope values
    # Reduces 26 raw sensor values to 24 processed sensor values

    data = np.column_stack([
        data[:, :quaternion_start],
        roll,
        pitch,
        data[:, quaternion_start + 4:]
    ])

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

    # Calculate features for each of the 24 processed sensor columns
    for i, name in enumerate(ML_SENSOR_COLUMNS):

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


# 60 sensor rows after resampling
# 26 raw sensor values per row
# 24 processed sensor values after quaternion conversion
# Each trial produces 24 x 15 = 360 features
# same calculation is performed for every letter during both training and live prediction
