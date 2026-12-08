
# Detect when the user starts and finishes an ASL gesture
# Prevent repeated predictions while holding the same letter
# Used by the automatic live prediction program

import numpy as np

from .config import (
    NUM_FLEX,
    NUM_CONTACTS,
    SENSOR_COLUMNS,
    GESTURE_START_FLEX,
    GESTURE_START_ACCEL,
    GESTURE_START_GYRO,
    GESTURE_END_ACCEL,
    GESTURE_END_GYRO,
    GESTURE_END_FLEX,
    GESTURE_SETTLE_SECONDS,
    RESET_FLEX_THRESHOLD,
    HAND_RESET_SECONDS,
)


class GestureDetector:

    def __init__(self):

        # Store the user's relaxed hand position
        self.rest_flex = None
        self.rest_contacts = None

        # Store previous sensor readings
        self.previous_flex = None
        self.previous_contacts = None

        # Track how long the hand has remained stationary
        self.still_since = None

        # Track how long the hand has been reset
        self.reset_since = None

        # Identify the location of each IMU measurement
        self.accel_start = SENSOR_COLUMNS.index("ax")
        self.gyro_start = SENSOR_COLUMNS.index("gx")

    def calibrate(self, readings):

        # Learn the user's resting hand position
        # using multiple sensor readings

        data = np.asarray(readings, dtype=float)

        if len(data) == 0:
            raise ValueError("No calibration readings")

        # Average resting flex sensor values
        self.rest_flex = np.mean(
            data[:, :NUM_FLEX],
            axis=0
        )

        # Determine resting contact sensor values
        contact_end = NUM_FLEX + NUM_CONTACTS

        self.rest_contacts = (
            np.mean(
                data[:, NUM_FLEX:contact_end],
                axis=0
            ) >= 0.5
        ).astype(int)

        self.previous_flex = None
        self.previous_contacts = None

        self.still_since = None
        self.reset_since = None

    def update(self, readings, timestamp):

        if self.rest_flex is None:
            raise ValueError("Calibrate the glove first")

        data = np.asarray(readings, dtype=float)

        # ---------- Separate sensor readings ----------

        flex = data[:NUM_FLEX]

        contact_end = NUM_FLEX + NUM_CONTACTS

        contacts = data[
            NUM_FLEX:contact_end
        ]

        accel = data[
            self.accel_start:self.accel_start + 3
        ]

        gyro = data[
            self.gyro_start:self.gyro_start + 3
        ]

        # ---------- Measure movement ----------

        # Calculate total acceleration magnitude
        accel_magnitude = np.linalg.norm(accel)

        # Calculate total gyroscope magnitude
        gyro_magnitude = np.linalg.norm(gyro)

        # Calculate how different the current handshape
        # is from the calibrated resting handshape
        flex_difference = np.mean(
            np.abs(flex - self.rest_flex)
        )

        # Check whether contact sensors have changed
        # from their resting values
        contact_difference = np.any(
            contacts != self.rest_contacts
        )

        # Compare current flex values to previous values
        if self.previous_flex is None:

            flex_change = 0
            contact_change = False

        else:

            flex_change = np.max(
                np.abs(flex - self.previous_flex)
            )

            contact_change = np.any(
                contacts != self.previous_contacts
            )

        self.previous_flex = flex.copy()
        self.previous_contacts = contacts.copy()

        # ---------- Detect gesture start ----------

        gesture_started = (
            flex_difference >= GESTURE_START_FLEX
            or contact_difference
            or accel_magnitude >= GESTURE_START_ACCEL
            or gyro_magnitude >= GESTURE_START_GYRO
        )

        # ---------- Detect gesture completion ----------

        # Check whether the hand has stopped moving
        # using both the IMU and handshape sensors

        hand_still = (
            accel_magnitude < GESTURE_END_ACCEL
            and gyro_magnitude < GESTURE_END_GYRO
            and flex_change < GESTURE_END_FLEX
            and not contact_change
        )

        if hand_still:

            if self.still_since is None:
                self.still_since = timestamp

        else:

            self.still_since = None

        gesture_finished = (
            self.still_since is not None
            and timestamp - self.still_since
            >= GESTURE_SETTLE_SECONDS
        )

        # ---------- Detect hand reset ----------

        # Hand must return close to the original
        # relaxed position and remain stationary

        hand_at_rest = (
            flex_difference < RESET_FLEX_THRESHOLD
            and not contact_difference
            and hand_still
        )

        if hand_at_rest:

            if self.reset_since is None:
                self.reset_since = timestamp

        else:

            self.reset_since = None

        hand_reset = (
            self.reset_since is not None
            and timestamp - self.reset_since
            >= HAND_RESET_SECONDS
        )

        # Return detection results to live prediction
        return {
            "gesture_started": gesture_started,
            "gesture_finished": gesture_finished,
            "hand_at_rest": hand_at_rest,
            "hand_reset": hand_reset,
            "flex_difference": flex_difference,
            "acceleration": accel_magnitude,
            "gyroscope": gyro_magnitude,
        }
