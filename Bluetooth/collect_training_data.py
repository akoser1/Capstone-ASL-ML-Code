
import asyncio
import csv
import time
from datetime import datetime

from bleak import BleakScanner, BleakClient

from src.config import (
    DEVICE_NAME,
    CHAR_UUID,
    DATA_PATH,
    NUM_FLEX,
    RECORD_SECONDS,
    COUNTDOWN_SECONDS,
    MIN_WINDOW_SAMPLES,
    FLEX_COLUMNS,
    CONTACT_COLUMNS,
    IMU_COLUMNS,
    VALID_LABELS,
)

from src.ble_utils import decode_packet
from src.features import extract_features


# ---------- Sensor columns ----------

FLEX_NAMES = FLEX_COLUMNS

# C1 = Inside pinky
# C2 = Inside ring
# C3 = Inside middle
# C4 = Top middle
# C5 = Index
# C6 = Thumb
#
# Each contact value is 0 (not touching) or 1 (touching).

CONTACT_NAMES = CONTACT_COLUMNS

IMU_NAMES = IMU_COLUMNS

HEADER = (
    ["session", "trial", "label", "timestamp"]
    + FLEX_NAMES
    + CONTACT_NAMES
    + IMU_NAMES
)

# Use a new file to preserve your original training data.
OUTPUT = DATA_PATH

# 10 flex + 5 contact + 10 IMU = 25 values
EXPECTED_VALUES = (
    NUM_FLEX
    + len(CONTACT_NAMES)
    + len(IMU_NAMES)
)


async def main():

    print("Searching for ESP32...")

    device = await BleakScanner.find_device_by_name(
        DEVICE_NAME,
        timeout=15,
    )

    if device is None:
        print("ESP32 not found. Check power and Bluetooth.")
        return

    file_exists = (
        OUTPUT.exists()
        and OUTPUT.stat().st_size > 0
    )

    # Prevent accidentally mixing different CSV formats.
    if file_exists:

        with OUTPUT.open("r", newline="") as f:
            existing_header = next(csv.reader(f), None)

        if existing_header != HEADER:

            print("Existing CSV has different columns.")
            print("Rename or move it before collecting.")
            return

    session = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    trial = 0

    active = False
    rows = []
    bad_packets = 0
    zero_packets = 0
    current_label = ""

    def on_data(sender, data):

        nonlocal bad_packets, zero_packets

        if not active:
            return

        try:

            # ---------- Decode sensor data ----------

            # 10 flex sensor values
            # 5 contact sensor values
            # 10 IMU values
            #
            # Sensor data is decoded and validated
            # using the shared Bluetooth decoder

            sensor_values = decode_packet(data)

            flex = sensor_values[:NUM_FLEX]

            if 0 in flex:

                zero_packets += 1

                if zero_packets == 1:

                    print("\nZero reading detected!")

                    for name, value in zip(
                        FLEX_NAMES, flex
                    ):
                        print(f"{name}: {value}")

            # ---------- Store sample ----------

            # All rows from one recording have the same
            # session, trial number, and letter label

            rows.append(
                [
                    session,
                    trial,
                    current_label,
                    time.perf_counter(),
                ]
                + sensor_values
            )

        except (ValueError, UnicodeDecodeError):

            bad_packets += 1

    print("Connecting...")

    async with BleakClient(device, timeout=30) as client:

        await client.start_notify(
            CHAR_UUID,
            on_data,
        )

        print("Connected!")
        print("Waiting for BLE readings to start...")

        await asyncio.sleep(5)

        with OUTPUT.open("a", newline="") as f:

            writer = csv.writer(f)

            if not file_exists:

                writer.writerow(HEADER)
                f.flush()

            while client.is_connected:

                # Run input separately so Bluetooth
                # communication is not blocked

                label = await asyncio.to_thread(
                    input,
                    "\nEnter ASL sign (A-Z), NONE, or EXIT: ",
                )

                label = label.strip().upper()

                if label == "EXIT":
                    break

                if label not in VALID_LABELS:

                    print("Enter A-Z or NONE.")
                    continue

                current_label = label
                trial += 1

                print(f"\nPreparing to record {label}...")

                # ---------- Recording instructions ----------

                if label in ("J", "Z"):

                    print(
                        "Prepare the starting handshape."
                    )

                    print(
                        "Perform the complete movement "
                        "once during recording."
                    )

                    print(
                        "Hold the final handshape until STOP."
                    )

                elif label == "NONE":

                    print(
                        "Relax your hand or perform ordinary "
                        "non-letter movements."
                    )

                else:

                    print(
                        "Form the letter before recording "
                        "and hold it until STOP."
                    )

                # Countdown before recording
                for seconds in range(
                    COUNTDOWN_SECONDS, 0, -1
                ):

                    print(f"{seconds}...")
                    await asyncio.sleep(1)

                rows = []
                bad_packets = 0
                zero_packets = 0

                print(f"RECORDING {label}!")

                active = True

                await asyncio.sleep(RECORD_SECONDS)

                active = False

                print("STOP!")
                print(f"Captured {len(rows)} samples.")

                if bad_packets:

                    print(
                        f"Malformed packets: {bad_packets}"
                    )

                if zero_packets:

                    print(
                        f"WARNING: {zero_packets} samples "
                        "contain a zero flex reading."
                    )

                if not rows:

                    print("No valid data received. Try again.")
                    continue

                # Reject incomplete recording trials
                if len(rows) < MIN_WINDOW_SAMPLES:

                    print(
                        "Not enough valid samples. "
                        "Please repeat this trial."
                    )

                    continue

                # Verify that this recording can be processed
                # by the same feature extraction used in training

                try:

                    readings = [
                        row[4:]
                        for row in rows
                    ]

                    timestamps = [
                        row[3]
                        for row in rows
                    ]

                    extract_features(
                        readings,
                        timestamps,
                    )

                except ValueError as error:

                    print(f"Invalid recording: {error}")
                    print("Please repeat this trial.")
                    continue

                choice = await asyncio.to_thread(
                    input,
                    "Save this trial? (Y/N): ",
                )

                choice = choice.strip().upper()

                if choice == "Y":

                    writer.writerows(rows)
                    f.flush()

                    print(
                        f"Saved {len(rows)} rows to {OUTPUT}"
                    )

                    print(
                        f"Trial {trial} saved for {label}."
                    )

                else:

                    print("Trial discarded.")

        if client.is_connected:

            await client.stop_notify(CHAR_UUID)

    print("\nCollection complete!")


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nCollection stopped.")
