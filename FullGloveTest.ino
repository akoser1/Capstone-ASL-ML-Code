#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <Wire.h>

// Set to 1 once the BNO080 is wired and "Adafruit BNO08x" is installed via Library Manager.
#define USE_IMU 1

#if USE_IMU
#include <Adafruit_BNO08x.h>
#endif

#define SERVICE_UUID "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define CHAR_UUID    "beb5483e-36e1-4688-b7f5-ea07361b26a8"

// ---------- Pins (GPIO numbers) ----------

// Three 4-to-1 multiplexers
const int MUX_COM[] = {36, 39, 34};  // mux outputs -> ADC1
const int MUX_S0 = 16, MUX_S1 = 17;  // shared selection pins

const int NUM_MUX = 3;
const int CHANNELS_PER_MUX = 4;
const int NUM_MUX_FLEX = 10;

// Six conductive fabric contact pads (TOUCH0..TOUCH5)
const int PAD_PINS[] = {
  4,   // C1 - TOUCH0 - Inside pinky - can touch C6
  13,  // C2 - TOUCH1 - Inside ring - can touch C6
  14,  // C3 - TOUCH2 - Inside middle - can touch C5, C6
  27,  // C4 - TOUCH3 - Top middle - can touch C5
  33,  // C5 - TOUCH4 - Index - can touch C3, C4
  32   // C6 - TOUCH5 - Thumb - can touch C1, C2, C3
};

const int NUM_PADS = 6;

// Number of physically possible contact combinations
const int NUM_CONTACTS = 5;

// Required contact combinations (zero-based array indices)
const int CONTACT_PAIRS[NUM_CONTACTS][2] = {
  {0, 5},  // C1C6 - Inside pinky and thumb
  {1, 5},  // C2C6 - Inside ring and thumb
  {2, 4},  // C3C5 - Inside middle and index
  {2, 5},  // C3C6 - Inside middle and thumb
  {3, 4}   // C4C5 - Top middle and index
};

// IMU I2C pins
const int IMU_SDA = 21, IMU_SCL = 22;
const int IMU_RST = -1;  // No dedicated reset pin specified

const int NUM_FLEX = NUM_MUX_FLEX;
const int NUM_IMU = 10;

// Total number of sensor values: 25
const int TOTAL_VALUES = NUM_FLEX + NUM_CONTACTS + NUM_IMU;

// ---------- Timing ----------
const int SAMPLES = 8;
const unsigned long SEND_DELAY_MS = 4000;     // let the laptop finish service discovery
const unsigned long PERIOD_MS = 50;           // ~20 packets/s

BLEServer *server;
BLECharacteristic *characteristic;
unsigned long connectedAt = 0, lastSend = 0;

#if USE_IMU
Adafruit_BNO08x bno08x(IMU_RST);
sh2_SensorValue_t imuEvent;

bool imuReady = false;
bool rotationReceived = false;
bool accelerationReceived = false;
bool gyroscopeReceived = false;
#endif

// qw,qx,qy,qz, ax,ay,az, gx,gy,gz
float imuVals[NUM_IMU] = {0};

class Callbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *s) {
    connectedAt = millis();
    Serial.println("Client connected");
  }

  void onDisconnect(BLEServer *s) {
    Serial.println("Client disconnected, advertising again");
    s->startAdvertising();
  }
};

// ---------- Flex reading ----------
int readAvg(int pin) {
  long sum = 0;

  for (int i = 0; i < SAMPLES; i++)
    sum += analogRead(pin);

  return sum / SAMPLES;
}

int readMux(int sensor) {

  // Determine which multiplexer contains the sensor
  int mux = sensor / CHANNELS_PER_MUX;

  // Determine which channel contains the sensor
  int ch = sensor % CHANNELS_PER_MUX;

  // Select the channel using the shared selection pins
  digitalWrite(MUX_S0, ch & 1);
  digitalWrite(MUX_S1, (ch >> 1) & 1);

  delayMicroseconds(100);        // let the mux output settle
  analogRead(MUX_COM[mux]);      // throw away first read to avoid bleed from previous channel

  return readAvg(MUX_COM[mux]);
}

// ---------- Contact pads ----------
// Returns a 5-bit mask: one bit per required pad pair.
// Bit order:
// C1C6, C2C6, C3C5, C3C6, C4C5

int readContacts() {
  int mask = 0;

  // Start with all contact pads as inputs
  for (int i = 0; i < NUM_PADS; i++) {
    pinMode(PAD_PINS[i], INPUT_PULLUP);
  }

  // Test only the required contact combinations
  for (int i = 0; i < NUM_CONTACTS; i++) {

    // Get the GPIO pins for the current contact pair
    int pinA = PAD_PINS[CONTACT_PAIRS[i][0]];
    int pinB = PAD_PINS[CONTACT_PAIRS[i][1]];

    // Drive the first contact pad LOW
    pinMode(pinA, OUTPUT_OPEN_DRAIN);
    digitalWrite(pinA, LOW);

    // Allow the electrical signal to settle
    delayMicroseconds(50);

    // Check whether the second pad is touching the first
    if (digitalRead(pinB) == LOW) {

      // Set the corresponding contact bit to 1
      mask |= (1 << i);
    }

    // Release the first contact pad
    pinMode(pinA, INPUT_PULLUP);
  }

  return mask;
}

// ---------- IMU ----------
#if USE_IMU
bool enableImuReports() {

  // Rotation vector (quaternion orientation) at 50 Hz
  bool rotationOK = bno08x.enableReport(
    SH2_ROTATION_VECTOR, 20000
  );

  // Linear acceleration without gravity at 50 Hz
  bool accelerationOK = bno08x.enableReport(
    SH2_LINEAR_ACCELERATION, 20000
  );

  // Calibrated gyroscope at 50 Hz
  bool gyroscopeOK = bno08x.enableReport(
    SH2_GYROSCOPE_CALIBRATED, 20000
  );

  if (!rotationOK)
    Serial.println("Failed to enable rotation vector");

  if (!accelerationOK)
    Serial.println("Failed to enable linear acceleration");

  if (!gyroscopeOK)
    Serial.println("Failed to enable gyroscope");

  return rotationOK && accelerationOK && gyroscopeOK;
}
#endif

void updateImu() {
#if USE_IMU

  // Re-enable sensor reports if the IMU resets
  if (bno08x.wasReset()) {

    rotationReceived = false;
    accelerationReceived = false;
    gyroscopeReceived = false;

    imuReady = enableImuReports();
  }

  if (!imuReady) return;

  while (bno08x.getSensorEvent(&imuEvent)) {

    // Quaternion orientation: qw, qx, qy, qz
    if (imuEvent.sensorId == SH2_ROTATION_VECTOR) {

      imuVals[0] = imuEvent.un.rotationVector.real;
      imuVals[1] = imuEvent.un.rotationVector.i;
      imuVals[2] = imuEvent.un.rotationVector.j;
      imuVals[3] = imuEvent.un.rotationVector.k;

      rotationReceived = true;

    // Linear acceleration: ax, ay, az (m/s^2)
    } else if (imuEvent.sensorId == SH2_LINEAR_ACCELERATION) {

      imuVals[4] = imuEvent.un.linearAcceleration.x;
      imuVals[5] = imuEvent.un.linearAcceleration.y;
      imuVals[6] = imuEvent.un.linearAcceleration.z;

      accelerationReceived = true;

    // Calibrated gyroscope: gx, gy, gz (rad/s)
    } else if (imuEvent.sensorId == SH2_GYROSCOPE_CALIBRATED) {

      imuVals[7] = imuEvent.un.gyroscope.x;
      imuVals[8] = imuEvent.un.gyroscope.y;
      imuVals[9] = imuEvent.un.gyroscope.z;

      gyroscopeReceived = true;
    }
  }

#endif
}

// ---------- Setup ----------
void setup() {
  Serial.begin(115200);

  analogReadResolution(12);
  analogSetAttenuation(ADC_11db);

  // Configure shared multiplexer selection pins
  pinMode(MUX_S0, OUTPUT);
  pinMode(MUX_S1, OUTPUT);

  // Start with channel Y0 selected
  digitalWrite(MUX_S0, LOW);
  digitalWrite(MUX_S1, LOW);

  // Configure all three multiplexer outputs as inputs
  for (int i = 0; i < NUM_MUX; i++) {
    pinMode(MUX_COM[i], INPUT);
  }

  // Configure all six contact pads as inputs
  for (int i = 0; i < NUM_PADS; i++) {
    pinMode(PAD_PINS[i], INPUT_PULLUP);
  }

#if USE_IMU

  Wire.begin(IMU_SDA, IMU_SCL);

  if (bno08x.begin_I2C()) {

    imuReady = enableImuReports();

    if (imuReady) {
      Serial.println("BNO080 ready");
    } else {
      Serial.println("BNO080 report setup failed");
    }

  } else {
    Serial.println("BNO080 not found");

    // Stop here to avoid collecting invalid IMU data
    while (true) {
      delay(1000);
    }
  }

#endif

  BLEDevice::init("ESP32-BLE");
  BLEDevice::setMTU(247);

  server = BLEDevice::createServer();
  server->setCallbacks(new Callbacks());

  BLEService *service = server->createService(SERVICE_UUID);

  characteristic = service->createCharacteristic(
    CHAR_UUID,
    BLECharacteristic::PROPERTY_READ |
    BLECharacteristic::PROPERTY_NOTIFY
  );

  characteristic->addDescriptor(new BLE2902());

  service->start();
  server->getAdvertising()->addServiceUUID(SERVICE_UUID);
  server->startAdvertising();

  Serial.println("BLE advertising as ESP32-BLE");
}

// ---------- Loop ----------
// Packet: F1..F10, 5 contact combinations,
// qw,qx,qy,qz, ax,ay,az, gx,gy,gz
// (25 CSV values)

void loop() {
  updateImu();   // drain IMU events every pass

  unsigned long now = millis();

  if (now - lastSend < PERIOD_MS) return;

  lastSend = now;

#if USE_IMU

  // Wait until all three IMU reports have provided data
  if (!imuReady ||
      !rotationReceived ||
      !accelerationReceived ||
      !gyroscopeReceived) {
    return;
  }

#endif

  int flex[NUM_FLEX];

  // Read all 10 flex sensors through the three multiplexers
  for (int i = 0; i < NUM_FLEX; i++) {
    flex[i] = readMux(i);
  }

  int contacts = readContacts();

  // Larger buffer to accommodate all 25 sensor values
  char buf[300];
  int len = 0;

  // Output the 10 flex sensor readings
  for (int i = 0; i < NUM_FLEX; i++) {

    int written = snprintf(
      buf + len,
      sizeof(buf) - len,
      "%d,",
      flex[i]
    );

    if (written < 0 || written >= sizeof(buf) - len)
      return;

    len += written;
  }

  // Five contact readings
  // Only physically possible contact combinations
  // C1C6, C2C6, C3C5, C3C6, C4C5

  for (int i = 0; i < NUM_CONTACTS; i++) {

    int written = snprintf(
      buf + len,
      sizeof(buf) - len,
      "%d,",
      (contacts >> i) & 1
    );

    if (written < 0 || written >= sizeof(buf) - len)
      return;

    len += written;
  }

  // Output the 10 IMU values
  // 4 quaternion, 3 linear acceleration, 3 gyroscope
  for (int i = 0; i < NUM_IMU; i++) {

    int written = snprintf(
      buf + len,
      sizeof(buf) - len,
      "%.3f%s",
      imuVals[i],
      (i < NUM_IMU - 1) ? "," : ""
    );

    if (written < 0 || written >= sizeof(buf) - len)
      return;

    len += written;
  }

  Serial.println(buf);   // always print, so you can debug over USB without Bluetooth

  if (server->getConnectedCount() > 0 &&
      now - connectedAt > SEND_DELAY_MS) {

    // Maximum notification payload for an MTU of 247 is 244 bytes
    // The connected client must negotiate a sufficiently large MTU
    if (len > 244) {
      Serial.println("BLE packet too large");
      return;
    }

    characteristic->setValue((uint8_t *)buf, len);
    characteristic->notify();
  }
}