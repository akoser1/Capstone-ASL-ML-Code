
import asyncio
import time

import joblib

from bleak import BleakScanner, BleakClient

from src.config import (
    DEVICE_NAME,
    CHAR_UUID,
    MODEL_PATH,
    RECORD_SECONDS,
    COUNTDOWN_SECONDS,
    MIN_WINDOW_SAMPLES,
    CONFIDENCE_THRESHOLD,
    RESET_SECONDS,
)

from src.ble_utils import decode_packet
from src.features import make_feature_frame


async def main():

    print("Loading trained Random Forest...")

    # Make sure the model has been trained
    if not MODEL_PATH.exists():

        print("Trained model not found.")
        print("Run python main.py to train the model.")
        return

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    print(
        "Supported labels:",
        ", ".join(model.classes_)
    )

    print("Searching for ESP32...")

    device = await BleakScanner.find_device_by_name(
        DEVICE_NAME,
        timeout=15
    )

    if device is None:

        print("ESP32 not found. Check Bluetooth and power.")
        return

    print("Connecting to ESP32...")

    active = False

    readings = []
    timestamps = []

    bad_packets = 0

    # Store the letters that have been recognized
    recognized_text = ""

    def on_data(sender, data):

        nonlocal bad_packets

        if not active:
            return

        try:

            # ---------- Decode comma-separated BLE packet ----------

            # 10 flex readings
            # 5 contact readings (0 or 1)
            # 10 IMU readings
            #
            # Decode and validate all 25 sensor values
            # using the same decoder as training data collection

            sensor_values = decode_packet(data)

            # Store readings from the complete recording window
            readings.append(sensor_values)

            timestamps.append(time.perf_counter())

        except (ValueError, UnicodeDecodeError):

            bad_packets += 1

    try:

        async with BleakClient(device, timeout=30) as client:

            await client.start_notify(
                CHAR_UUID,
                on_data
            )

            print("Connected!")
            print("Waiting for sensor readings...")

            await asyncio.sleep(5)

            print("\nASL FULL GLOVE LIVE DEMO")

            print("Perform any trained ASL letter.")
            print("Hold static letters during recording.")
            print("Perform J or Z once during recording.")

            print("Press Ctrl+C to stop.\n")

            while client.is_connected:

                # ---------- Prepare for next letter ----------

                print("\n------------------------------")
                print("READY FOR NEXT LETTER")
                print("------------------------------")

                print("Prepare your handshape.")

                for seconds in range(
                    COUNTDOWN_SECONDS, 0, -1
                ):

                    print(f"{seconds}...")
                    await asyncio.sleep(1)

                # Clear previous sensor readings
                readings = []
                timestamps = []
                bad_packets = 0

                # ---------- Record complete gesture ----------

                print("PERFORM YOUR LETTER!")

                active = True

                await asyncio.sleep(RECORD_SECONDS)

                active = False

                print("STOP!")

                print(
                    f"Captured {len(readings)} samples."
                )

                if bad_packets:

                    print(
                        f"Malformed packets: {bad_packets}"
                    )

                # Reject incomplete recordings
                if len(readings) < MIN_WINDOW_SAMPLES:

                    print(
                        "Not enough sensor readings. "
                        "Please try again."
                    )

                    await asyncio.sleep(RESET_SECONDS)
                    continue

                # ---------- Build model input ----------

                # Convert the complete recording window
                # into the same features used during training

                try:

                    X_live = make_feature_frame(
                        readings,
                        timestamps,
                    )

                except ValueError as error:

                    print(f"Invalid recording: {error}")

                    await asyncio.sleep(RESET_SECONDS)
                    continue

                # Verify model and configuration match the glove
                if model.n_features_in_ != X_live.shape[1]:

                    raise ValueError(
                        f"Trained model expects "
                        f"{model.n_features_in_} features, "
                        f"but the recording provides "
                        f"{X_live.shape[1]}. "
                        "Run python main.py to retrain."
                    )

                # Verify the feature names and order
                if list(X_live.columns) != list(
                    model.feature_names_in_
                ):

                    raise ValueError(
                        "Model features do not match "
                        "the current sensor configuration. "
                        "Run python main.py to retrain."
                    )

                # ---------- Predict ----------

                probabilities = model.predict_proba(
                    X_live
                )[0]

                best_index = probabilities.argmax()

                prediction = model.classes_[best_index]

                confidence = probabilities[best_index]

                print("\nPrediction:", prediction)

                print(
                    f"RF probability: {confidence:.1%}"
                )

                # ---------- Accept or reject prediction ----------

                # Reject predictions with low probability
                if confidence < CONFIDENCE_THRESHOLD:

                    print(
                        "Uncertain prediction. Try again."
                    )

                # NONE represents resting or non-letter movements
                elif prediction == "NONE":

                    print("No letter detected.")

                else:

                    # Append the recognized letter to the text
                    recognized_text += prediction

                    print("LETTER ACCEPTED!")

                # ---------- Display recognized text ----------

                print(
                    f"\nRecognized text: {recognized_text}"
                )

                # Give the user time to relax their hand
                # before performing the next letter

                print("\nRelax your hand.")

                await asyncio.sleep(RESET_SECONDS)

            if client.is_connected:

                await client.stop_notify(CHAR_UUID)

    except asyncio.CancelledError:

        pass

    except KeyboardInterrupt:

        pass

    print("\nLive prediction stopped.")

    print(f"Final recognized text: {recognized_text}")


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nDisconnected.")
