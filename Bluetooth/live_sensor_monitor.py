# Continuously display raw sensor readings over Bluetooth
# Output matches the Arduino Serial Monitor

import asyncio
import sys
from pathlib import Path

from bleak import BleakScanner, BleakClient

# Allow imports from the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.config import DEVICE_NAME, CHAR_UUID


# ---------- Receive Bluetooth readings ----------

def on_data(sender, data):

    # Decode and display the original comma-separated packet
    print(data.decode("utf-8").strip(), flush=True)


# ---------- Bluetooth connection ----------

async def main():

    # Search for the ESP32 Bluetooth device
    device = await BleakScanner.find_device_by_name(
        DEVICE_NAME,
        timeout=15.0
    )

    if device is None:
        return

    # Connect to the ESP32
    async with BleakClient(device) as client:

        # Subscribe to incoming sensor readings
        await client.start_notify(
            CHAR_UUID,
            on_data
        )

        # Continuously receive sensor readings
        while client.is_connected:
            await asyncio.sleep(0.1)


# ---------- Start program ----------

if __name__ == "__main__":

    try:
        asyncio.run(main())

    except KeyboardInterrupt:
        pass