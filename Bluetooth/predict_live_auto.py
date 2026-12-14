
# Automatically recognize ASL letters using Bluetooth
# Supports both automatic and timed recognition
# Can run in the terminal or through the graphical interface

import asyncio
import time

from collections import deque

import joblib

from bleak import BleakScanner, BleakClient

from src.config import (
    DEVICE_NAME,
    CHAR_UUID,
    MODEL_PATH,
    RECORD_SECONDS,
    COUNTDOWN_SECONDS,
    MIN_WINDOW_SAMPLES,
    MAX_SAMPLE_GAP,
    CONFIDENCE_THRESHOLD,
    PREDICTION_INTERVAL,
    STABLE_PREDICTIONS,
    CALIBRATION_SECONDS,
    GESTURE_TIMEOUT,
    RESET_SECONDS,
)

from src.ble_utils import decode_packet
from src.features import make_feature_frame
from src.gesture_detection import GestureDetector


class LiveRecognizer:

    def __init__(
        self,
        mode="Automatic",
        event_callback=None
    ):

        if mode not in ("Automatic", "Timed"):
            raise ValueError("Invalid recognition mode")

        self.mode = mode

        # Callback allows the terminal and GUI
        # to receive the same recognition results
        self.event_callback = event_callback

        self.model = None
        self.running = False

        self.detector = GestureDetector()

        # Store recent sensor readings and timestamps
        self.buffer = deque()

        # Store readings for timed recording
        self.timed_rows = []

        # Store readings for resting hand calibration
        self.calibration_rows = []

        self.calibrating = False
        self.timed_recording = False

        self.state = "READY"

        self.gesture_start_time = None
        self.last_prediction_time = 0

        # Track consecutive matching predictions
        self.previous_prediction = None
        self.prediction_count = 0

        self.latest_detection = None
        self.last_packet_time = None

        self.bad_packets = 0

    def emit(self, event, value):

        # Send recognition results to the GUI or terminal
        if self.event_callback is not None:
            self.event_callback(event, value)

    def set_status(self, status):

        self.emit("status", status)

    def stop(self):

        self.running = False

    def clear_predictions(self):

        self.previous_prediction = None
        self.prediction_count = 0

    def wait_for_reset(self, message):

        # Prevent another letter from being accepted
        # until the user relaxes their hand

        self.state = "WAIT_RESET"

        self.buffer.clear()
        self.clear_predictions()

        self.detector.reset_since = None

        self.set_status(message)

    def on_data(self, sender, data):

        # ---------- Decode Bluetooth sensor data ----------

        try:

            sensor_values = decode_packet(data)

        except (ValueError, UnicodeDecodeError):

            self.bad_packets += 1
            return

        timestamp = time.perf_counter()

        # Reset motion timers if Bluetooth data was interrupted
        if self.last_packet_time is not None:

            if timestamp - self.last_packet_time > MAX_SAMPLE_GAP:

                self.detector.still_since = None
                self.detector.reset_since = None
                self.detector.previous_flex = None
                self.detector.previous_contacts = None

                self.clear_predictions()

                if self.state == "RECORDING":

                    self.wait_for_reset(
                        "Data interrupted. Relax your hand."
                    )

        self.last_packet_time = timestamp

        # ---------- Resting hand calibration ----------

        if self.calibrating:

            self.calibration_rows.append(
                (timestamp, sensor_values)
            )

            return

        # ---------- Timed recording mode ----------

        if self.mode == "Timed":

            if self.timed_recording:

                self.timed_rows.append(
                    (timestamp, sensor_values)
                )

            return

        # ---------- Automatic gesture detection ----------

        if self.detector.rest_flex is None:
            return

        detection = self.detector.update(
            sensor_values,
            timestamp
        )

        self.latest_detection = detection

        # Keep approximately the most recent
        # three seconds of sensor readings

        self.buffer.append(
            (timestamp, sensor_values)
        )

        while self.buffer:

            oldest_timestamp = self.buffer[0][0]

            if timestamp - oldest_timestamp > RECORD_SECONDS:

                self.buffer.popleft()

            else:

                break

        # ---------- Wait for hand reset ----------

        if self.state == "WAIT_RESET":

            if detection["hand_reset"]:

                self.state = "READY"

                self.buffer.clear()
                self.clear_predictions()

                self.set_status(
                    "READY FOR NEXT LETTER"
                )

            return

        # ---------- Detect beginning of gesture ----------

        if self.state == "READY":

            if detection["gesture_started"]:

                self.state = "RECORDING"

                self.gesture_start_time = timestamp

                self.clear_predictions()

                self.last_prediction_time = 0

                self.set_status(
                    "Gesture detected. Complete your sign."
                )

    def predict_window(self, rows):

        # Make sure enough readings were received
        if len(rows) < MIN_WINDOW_SAMPLES:

            raise ValueError(
                "Not enough sensor readings"
            )

        timestamps = [
            row[0]
            for row in rows
        ]

        readings = [
            row[1]
            for row in rows
        ]

        # ---------- Build model input ----------

        # Use the exact same feature extraction
        # that was used during model training

        X_live = make_feature_frame(
            readings,
            timestamps
        )

        # Verify model and configuration match
        if self.model.n_features_in_ != X_live.shape[1]:

            raise RuntimeError(
                "Model feature count does not match. "
                "Run python main.py to retrain."
            )

        if list(X_live.columns) != list(
            self.model.feature_names_in_
        ):

            raise RuntimeError(
                "Model feature names do not match. "
                "Run python main.py to retrain."
            )

        # ---------- Predict ----------

        probabilities = self.model.predict_proba(
            X_live
        )[0]

        best_index = probabilities.argmax()

        prediction = self.model.classes_[best_index]

        confidence = float(
            probabilities[best_index]
        )

        # Send prediction to the interface
        self.emit(
            "prediction",
            (prediction, confidence)
        )

        return prediction, confidence

    async def calibrate_hand(self):

        # Learn the user's relaxed hand position
        self.set_status(
            "Calibration: relax your hand and keep it still."
        )

        # Give the user time to prepare
        await asyncio.sleep(2)

        if not self.running:
            return False

        self.calibration_rows = []

        self.calibrating = True

        await asyncio.sleep(CALIBRATION_SECONDS)

        self.calibrating = False

        if not self.running:
            return False

        if len(self.calibration_rows) < MIN_WINDOW_SAMPLES:

            raise RuntimeError(
                "Not enough calibration readings. "
                "Check Bluetooth and restart."
            )

        timestamps = [
            row[0]
            for row in self.calibration_rows
        ]

        readings = [
            row[1]
            for row in self.calibration_rows
        ]

        # Verify calibration data is complete
        make_feature_frame(
            readings,
            timestamps
        )

        self.detector.calibrate(readings)

        self.buffer.clear()

        self.state = "WAIT_RESET"

        self.set_status(
            "Calibration complete. Keep your hand relaxed."
        )

        return True

    async def automatic_loop(self, client):

        # Automatic recognition begins with calibration
        if not await self.calibrate_hand():
            return

        while self.running and client.is_connected:

            await asyncio.sleep(0.05)

            now = time.perf_counter()

            # Do not classify stale Bluetooth readings
            if self.last_packet_time is None:
                continue

            if now - self.last_packet_time > MAX_SAMPLE_GAP:
                continue

            if self.state != "RECORDING":
                continue

            elapsed = now - self.gesture_start_time

            # Prevent getting stuck on an uncertain gesture
            if elapsed >= GESTURE_TIMEOUT:

                self.wait_for_reset(
                    "Gesture not recognized. Relax and retry."
                )

                continue

            # Wait for a complete three-second gesture window
            if elapsed < RECORD_SECONDS:
                continue

            # Limit how frequently predictions are made
            if (
                now - self.last_prediction_time
                < PREDICTION_INTERVAL
            ):

                continue

            self.last_prediction_time = now

            if self.latest_detection is None:
                continue

            # Do not accept a letter while the hand is moving
            # Important for motion letters J and Z

            if not self.latest_detection["gesture_finished"]:

                self.clear_predictions()

                self.set_status(
                    "Complete your movement."
                )

                continue

            # Returning to rest before acceptance
            # means the user must retry the gesture
            if self.latest_detection["hand_at_rest"]:

                self.wait_for_reset(
                    "Gesture ended too early. Please retry."
                )

                continue

            self.set_status("Analyzing gesture...")

            try:

                prediction, confidence = self.predict_window(
                    list(self.buffer)
                )

            except ValueError:

                self.clear_predictions()
                continue

            # Reject NONE and uncertain predictions
            if (
                prediction == "NONE"
                or confidence < CONFIDENCE_THRESHOLD
            ):

                self.clear_predictions()
                continue

            # Check for consecutive matching predictions
            if prediction == self.previous_prediction:

                self.prediction_count += 1

            else:

                self.previous_prediction = prediction
                self.prediction_count = 1

            # Accept only consistent predictions
            if self.prediction_count >= STABLE_PREDICTIONS:

                self.emit(
                    "accepted",
                    prediction
                )

                self.wait_for_reset(
                    f"{prediction} ACCEPTED - Relax your hand."
                )

    async def timed_loop(self, client):

        # Timed mode does not require hand calibration
        # Provides a backup if automatic recognition
        # is having difficulty detecting gestures

        while self.running and client.is_connected:

            self.set_status(
                "READY FOR NEXT LETTER"
            )

            for seconds in range(
                COUNTDOWN_SECONDS, 0, -1
            ):

                if not self.running:
                    return

                self.set_status(
                    f"Prepare your handshape: {seconds}"
                )

                await asyncio.sleep(1)

            if not self.running:
                return

            self.timed_rows = []

            self.set_status(
                "PERFORM YOUR LETTER!"
            )

            self.timed_recording = True

            await asyncio.sleep(RECORD_SECONDS)

            self.timed_recording = False

            if not self.running:
                return

            try:

                prediction, confidence = self.predict_window(
                    self.timed_rows
                )

            except ValueError as error:

                self.set_status(
                    f"Invalid recording: {error}"
                )

                await asyncio.sleep(RESET_SECONDS)

                continue

            if prediction == "NONE":

                self.set_status(
                    "No letter detected."
                )

            elif confidence < CONFIDENCE_THRESHOLD:

                self.set_status(
                    "Uncertain prediction. Try again."
                )

            else:

                self.emit(
                    "accepted",
                    prediction
                )

                self.set_status(
                    f"{prediction} ACCEPTED - Relax your hand."
                )

            await asyncio.sleep(RESET_SECONDS)

    async def run(self):

        self.running = True

        try:

            # ---------- Load trained Random Forest ----------

            if not MODEL_PATH.exists():

                raise FileNotFoundError(
                    "Trained model not found. "
                    "Run python main.py first."
                )

            self.set_status(
                "Loading trained Random Forest..."
            )

            self.model = joblib.load(MODEL_PATH)

            self.emit(
                "labels",
                list(self.model.classes_)
            )

            if "NONE" not in self.model.classes_:

                self.emit(
                    "warning",
                    "Model has no NONE class."
                )

            # ---------- Connect to ESP32 ----------

            self.set_status(
                "Searching for ESP32..."
            )

            device = await BleakScanner.find_device_by_name(
                DEVICE_NAME,
                timeout=15
            )

            if not self.running:
                return

            if device is None:

                raise RuntimeError(
                    "ESP32 not found. Check Bluetooth and power."
                )

            self.set_status(
                "Connecting to ESP32..."
            )

            async with BleakClient(
                device,
                timeout=30
            ) as client:

                if not self.running:
                    return

                await client.start_notify(
                    CHAR_UUID,
                    self.on_data
                )

                self.emit("connection", True)

                self.set_status(
                    "Connected! Waiting for sensor readings..."
                )

                # Arduino waits before transmitting BLE data
                await asyncio.sleep(5)

                if self.running:

                    if self.mode == "Automatic":

                        await self.automatic_loop(client)

                    else:

                        await self.timed_loop(client)

                if client.is_connected:

                    await client.stop_notify(
                        CHAR_UUID
                    )

        except Exception as error:

            self.emit(
                "error",
                str(error)
            )

        finally:

            self.running = False

            self.emit("connection", False)

            self.emit("finished", None)


# ---------- Terminal interface ----------

async def main():

    recognized_text = ""

    def terminal_event(event, value):

        nonlocal recognized_text

        if event == "status":

            print(value)

        elif event == "connection":

            if value:
                print("Bluetooth connected.")
            else:
                print("Bluetooth disconnected.")

        elif event == "prediction":

            prediction, confidence = value

            print(
                f"Prediction: {prediction} "
                f"({confidence:.1%})"
            )

        elif event == "accepted":

            recognized_text += value

            print(
                f"\nRecognized text: {recognized_text}\n"
            )

        elif event == "labels":

            print(
                "Supported labels:",
                ", ".join(value)
            )

        elif event == "warning":

            print("WARNING:", value)

        elif event == "error":

            print("ERROR:", value)

    recognizer = LiveRecognizer(
        mode="Automatic",
        event_callback=terminal_event
    )

    try:

        await recognizer.run()

    finally:

        recognizer.stop()

        print(
            f"\nFinal recognized text: {recognized_text}"
        )


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nLive prediction stopped.")
