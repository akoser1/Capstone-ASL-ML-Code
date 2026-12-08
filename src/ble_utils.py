
# Decode Bluetooth sensor readings from the ESP32
# Shared by training data collection and live prediction

import math

from .config import (
    NUM_FLEX,
    NUM_CONTACTS,
    EXPECTED_VALUES,
)


def decode_packet(data):

    # Decode comma-separated BLE packet
    values = data.decode("utf-8").strip().split(",")

    # Verify that all 25 sensor values were received
    if len(values) != EXPECTED_VALUES:

        raise ValueError(
            f"Expected {EXPECTED_VALUES} values, "
            f"received {len(values)}"
        )

    # ---------- 10 flex sensor values ----------

    flex = [
        int(x)
        for x in values[:NUM_FLEX]
    ]

    # ---------- 5 contact sensor values ----------

    contact_start = NUM_FLEX
    contact_end = contact_start + NUM_CONTACTS

    contacts = [
        int(x)
        for x in values[contact_start:contact_end]
    ]

    # ---------- 10 IMU values ----------

    imu = [
        float(x)
        for x in values[contact_end:]
    ]

    # ---------- Validate sensor data ----------

    # ESP32 uses 12-bit analog readings
    if any(not 0 <= x <= 4095 for x in flex):
        raise ValueError("Invalid flex sensor reading")

    # Each contact value is 0 (not touching) or 1 (touching)
    if any(x not in (0, 1) for x in contacts):
        raise ValueError("Invalid contact sensor reading")

    # Check for invalid IMU values
    if not all(math.isfinite(x) for x in imu):
        raise ValueError("Invalid IMU reading")

    # Combine all 25 sensor values
    return flex + contacts + imu
