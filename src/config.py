
# Stores the settings and variables used by the other Python files

from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
    # Location of current Python file and then converts that location to a Path object
    # .resolve() converts it to an absolute path
    # Goes up two parents to reach main project directory (ASL ML Code)

# Dataset location
DATA_PATH = BASE_DIR / "asl_training_data_full_glove.csv"
    # Will know where to find measurements
    # New CSV file to prevent mixing old and new sensor data

# Model storage
MODEL_DIR = BASE_DIR / "models"
    # Will know where model is saved

MODEL_PATH = MODEL_DIR / "random_forest_full_glove.joblib"
    # Will know where RF is saved
    # .joblib is the trained model (can load this)


# ---------- Bluetooth settings ----------

DEVICE_NAME = "ESP32-BLE"
CHAR_UUID = "beb5483e-36e1-4688-b7f5-ea07361b26a8"


# ---------- Sensor configuration ----------

# 10 Flex Sensors
# All 10 flex sensors are connected through three 4-to-1 multiplexers
FLEX_COLUMNS = [
    "MC0", "MC1", "MC2", "MC3",
    "MC4", "MC5", "MC6", "MC7",
    "MC8", "MC9"
]

# 6 Contact Sensor Combinations
CONTACT_COLUMNS = [
    "C1C6",  # Inside pinky and thumb
    "C2C6",  # Inside ring and thumb
    "C3C5",  # Inside middle and index
    "C3C6",  # Inside middle and thumb
    "C4C5",  # Top middle and index
    "C4C6"   # Top middle and thumb
]

# BNO080 IMU
IMU_COLUMNS = [
    "qw", "qx", "qy", "qz",  # Quaternion orientation
    "ax", "ay", "az",        # Linear acceleration
    "gx", "gy", "gz"         # Calibrated gyroscope
]

# Combine all raw sensor columns
# Must match the order sent by FullGloveTest.ino
SENSOR_COLUMNS = (
    FLEX_COLUMNS
    + CONTACT_COLUMNS
    + IMU_COLUMNS
)

NUM_FLEX = len(FLEX_COLUMNS)
NUM_CONTACTS = len(CONTACT_COLUMNS)
NUM_IMU = len(IMU_COLUMNS)

# 10 flex + 6 contact + 10 IMU = 26 values
EXPECTED_VALUES = len(SENSOR_COLUMNS)


# ---------- Processed ML sensor configuration ----------

# Convert the four quaternion values into roll and pitch
# Removes absolute yaw so the model does not depend on
# which direction the user is facing in the room
#
# Keep linear acceleration and gyroscope values
# to preserve movement information for letters J and Z

ML_IMU_COLUMNS = [
    "roll", "pitch",         # Hand orientation without yaw
    "ax", "ay", "az",        # Linear acceleration
    "gx", "gy", "gz"         # Calibrated gyroscope
]

# Combine all processed sensor columns used by the RF
# Raw Bluetooth packets and CSV columns remain unchanged

ML_SENSOR_COLUMNS = (
    FLEX_COLUMNS
    + CONTACT_COLUMNS
    + ML_IMU_COLUMNS
)

# 10 flex + 6 contact + 8 processed IMU = 24 values


# ---------- Recording settings ----------

SAMPLE_RATE = 20
    # ESP32 targets approximately 20 packets per second

RECORD_SECONDS = 3
    # Record each letter for three seconds
    # Static letters are held during this time
    # J and Z perform one complete movement

COUNTDOWN_SECONDS = 3
    # Gives the user time to prepare their hand

WINDOW_SAMPLES = SAMPLE_RATE * RECORD_SECONDS
    # Approximately 60 sensor readings per trial
    # Resample each trial to the same number of readings

MIN_WINDOW_SAMPLES = 45
    # Minimum number of valid readings required
    # Reject incomplete recording trials

NUM_SEGMENTS = 6
    # Divide each recording into six time-ordered sections
    # Helps preserve the motion of letters J and Z

MIN_WINDOW_DURATION = 2.5
    # Minimum time span covered by received sensor readings

MAX_SAMPLE_GAP = 0.25
    # Reject recordings with large gaps in Bluetooth data


# ---------- Target variable ----------

TARGET_COLUMN = "label"
    # This is a labeled column in CSV

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

VALID_LABELS = LETTERS + ["NONE"]
    # NONE represents resting or non-letter movements


# ---------- Dataset splitting ----------

TEST_SIZE = 0.20
    # 20% of data will be reserved for testing
    # Want to avoid placing sensor measurements from the same recording
    # trial in both training and testing

RANDOM_STATE = 42
    # Keep this integer consistent so it makes it easier to
    # compare experiments


# ---------- Random Forest parameters ----------

N_ESTIMATORS = 150  # How many decision trees RF will have
    # Increasing trees improves stability but increases training time and memory usage

MAX_DEPTH = None  # Trees continue growing until other stopping conditions reached
    # Deeper trees can learn more complicated relationships but may overfit

MIN_SAMPLES_SPLIT = 2  # Node must contain 2 samples to be considered for splitting
    # Increasing this value can restrict tree complexity

MIN_SAMPLES_LEAF = 1  # Min num of training samples that must remain in each resulting leaf
    # Large min leaf sizes can help reduce overfitting

# I got these numbers from:
# https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html


# ---------- Live prediction settings ----------

CONFIDENCE_THRESHOLD = 0.75
    # Minimum Random Forest probability required to accept a letter
    # Can adjust after testing the model

PREDICTION_INTERVAL = 0.25
    # Time between predictions for future automatic recognition

RESET_SECONDS = 2
    # Gives the user time to relax their hand between letters


# ---------- Automatic gesture detection settings ----------

STABLE_PREDICTIONS = 3
    # Number of consecutive matching predictions
    # required before accepting a letter

HAND_RESET_SECONDS = 0.75
    # Amount of time the hand must remain near its
    # calibrated resting position before another letter

GESTURE_START_FLEX = 100
    # Average change in flex readings from resting position
    # used to help detect the start of a gesture

GESTURE_START_ACCEL = 0.8
    # Linear acceleration threshold in m/s^2

GESTURE_START_GYRO = 0.4
    # Gyroscope threshold in radians per second

GESTURE_END_ACCEL = 0.5
    # Linear acceleration threshold for a stationary hand

GESTURE_END_GYRO = 0.25
    # Gyroscope threshold for a stationary hand

GESTURE_END_FLEX = 60
    # Maximum flex change between recent readings
    # when checking whether the hand has settled

GESTURE_SETTLE_SECONDS = 0.4
    # Hand must settle before a letter can be accepted

RESET_FLEX_THRESHOLD = 70
    # Average flex difference allowed from resting position

CALIBRATION_SECONDS = 3
    # Record the user's relaxed hand position when starting
    # the automatic live demo

GESTURE_TIMEOUT = 8
    # Maximum time allowed to recognize one gesture
    # before asking the user to reset their hand
