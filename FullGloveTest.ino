#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <Wire.h>
#include <esp_task_wdt.h>
#include <esp_system.h>

// Requires SparkFun BNO08x Arduino Library and ESP32 Arduino core 3.x.
#define USE_IMU 1

#if USE_IMU
#include <SparkFun_BNO08x_Arduino_Library.h>
#include <sh2_SensorValue.h>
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

// Six conductive fabric contact pads (read digitally with pull-ups)
const int PAD_PINS[] = {
  4,   // C1 - Inside pinky  - can touch C6
  13,  // C2 - Inside ring   - can touch C6
  14,  // C3 - Inside middle - can touch C5, C6
  27,  // C4 - Top middle    - can touch C5
  33,  // C5 - Index         - can touch C3, C4
  32   // C6 - Thumb         - can touch C1, C2, C3
};

const int NUM_PADS = 6;

// Number of physically possible contact combinations
const int NUM_CONTACTS = 6;

// Required contact combinations (zero-based array indices)
const int CONTACT_PAIRS[NUM_CONTACTS][2] = {
  {0, 5},  // C1C6 - Inside pinky and thumb
  {1, 5},  // C2C6 - Inside ring and thumb
  {2, 4},  // C3C5 - Inside middle and index
  {2, 5},  // C3C6 - Inside middle and thumb
  {3, 4},  // C4C5 - Top middle and index
  {3, 5}   // C4C6 - Top middle and thumb
};

// IMU I2C pins
const int IMU_SDA = 21, IMU_SCL = 22;
const int IMU_RST = 25;  // Existing hardware reset wire
const uint8_t IMU_ADDR = 0x4A;

const int NUM_FLEX = NUM_MUX_FLEX;
const int NUM_IMU = 10;

// Total number of sensor values: 25
const int TOTAL_VALUES = NUM_FLEX + NUM_CONTACTS + NUM_IMU;

// ---------- Timing ----------
const int SAMPLES = 8;
const unsigned long SEND_DELAY_MS = 4000;     // let the laptop finish service discovery
const unsigned long PERIOD_MS = 50;           // ~20 packets/s
const uint32_t IMU_REPORT_US = 100000;       // true 10 Hz per report
const unsigned long IMU_POLL_MS = 20;       // successful diagnostic polling interval
const unsigned long IMU_FRESH_MS = 1000;    // do not stream stale IMU samples
const unsigned long IMU_REENABLE_MS = 2000; // one report re-request after a stall
const unsigned long IMU_RESTART_MS = 10000; // persistent failure -> clean reboot
const bool IMU_AUTO_RESTART = true;         // false to inspect failures without reboot
const bool IMU_DEBUG_COUNTS = false;        // true to print report counts each second
const uint32_t WDT_TIMEOUT_MS = 5000;

BLEServer *server;
BLECharacteristic *characteristic;
volatile unsigned long connectedAt = 0;   // set from the BLE task, read in loop()
unsigned long lastSend = 0;

#if USE_IMU
BNO08x imu;
bool imuReady = false;
bool haveReport[3] = {false, false, false};
unsigned long lastReport[3] = {0, 0, 0};
unsigned long reportCount[3] = {0, 0, 0};
unsigned long lastPoll = 0;
unsigned long lastHealthy = 0;
unsigned long lastReportRequest = 0;
unsigned long lastImuStatus = 0;
bool reenableTried = false;
bool imuWasHealthy = false;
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
// SH2 invokes this callback synchronously when servicing the I2C bus.
// Capture every report, even when several reports arrive in one packet.
void onImuReport(void *cookie, sh2_SensorEvent_t *rawEvent) {
  (void)cookie;
  sh2_SensorValue_t event = {};
  if (sh2_decodeSensorEvent(&event, rawEvent) != 0) return;

  int index;
  switch (event.sensorId) {
    case SH2_ROTATION_VECTOR:
      imuVals[0] = event.un.rotationVector.real;
      imuVals[1] = event.un.rotationVector.i;
      imuVals[2] = event.un.rotationVector.j;
      imuVals[3] = event.un.rotationVector.k;
      index = 0;
      break;
    case SH2_LINEAR_ACCELERATION:
      imuVals[4] = event.un.linearAcceleration.x;
      imuVals[5] = event.un.linearAcceleration.y;
      imuVals[6] = event.un.linearAcceleration.z;
      index = 1;
      break;
    case SH2_GYROSCOPE_CALIBRATED:
      imuVals[7] = event.un.gyroscope.x;
      imuVals[8] = event.un.gyroscope.y;
      imuVals[9] = event.un.gyroscope.z;
      index = 2;
      break;
    default:
      return;
  }
  haveReport[index] = true;
  lastReport[index] = millis();
  reportCount[index]++;
}

bool imuDataFresh(unsigned long now) {
  if (!imuReady) return false;
  for (int i = 0; i < 3; i++) {
    if (!haveReport[i] || now - lastReport[i] > IMU_FRESH_MS) return false;
  }
  return true;
}

void enableImuReports() {
  for (int i = 0; i < 3; i++) haveReport[i] = false;
  // Use the 32-bit microsecond API, not the millisecond wrappers
  // which can overflow when converting 100 ms to microseconds.
  bool q = imu.enableReport(SH2_ROTATION_VECTOR, IMU_REPORT_US);
  bool a = imu.enableReport(SH2_LINEAR_ACCELERATION, IMU_REPORT_US);
  bool g = imu.enableReport(SH2_GYROSCOPE_CALIBRATED, IMU_REPORT_US);
  Serial.printf("IMU report requests: rotation=%s accel=%s gyro=%s\n",
                q ? "OK" : "FAILED", a ? "OK" : "FAILED", g ? "OK" : "FAILED");
  lastReportRequest = millis();
}

void startImu() {
  // Same manual reset sequence as the successful SparkFun test.
  pinMode(IMU_RST, OUTPUT);
  digitalWrite(IMU_RST, HIGH);
  delay(10);
  digitalWrite(IMU_RST, LOW);
  delay(20);
  digitalWrite(IMU_RST, HIGH);
  delay(1000);

  Wire.begin(IMU_SDA, IMU_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(100);

  Serial.println("Initializing BNO085 (SparkFun)...");
  // Reset is handled manually above; INT remains disconnected.
  imuReady = imu.begin(IMU_ADDR, Wire);
  if (imuReady) {
    // The normal getter exposes only the last decoded event per service call.
    // Replace its sensor callback before enabling any reports.
    imuReady = (sh2_setSensorCallback(onImuReport, NULL) == 0);
  }
  if (imuReady) {
    Serial.println("BNO085 initialized; waiting for all three report types");
    enableImuReports();
  } else {
    Serial.println("BNO085 initialization FAILED");
  }
  lastHealthy = lastPoll = lastImuStatus = millis();
}
#endif

void updateImu() {
#if USE_IMU
  unsigned long now = millis();
  if (imuReady && now - lastPoll >= IMU_POLL_MS) {
    // Do not busy-poll or drain with an unbounded while loop.
    if (imu.wasReset()) {
      Serial.println("IMU reset detected; re-requesting reports");
      imuWasHealthy = false;
      enableImuReports();
    }
    sh2_service();
    // A reset can arrive during service; invalidate old data immediately.
    if (imu.wasReset()) {
      Serial.println("IMU reset detected; re-requesting reports");
      imuWasHealthy = false;
      enableImuReports();
    }
    lastPoll = millis(); // minimum 20 ms between completed service and next poll
  }
  now = millis();
  bool fresh = imuDataFresh(now);
  if (fresh) {
    lastHealthy = now;
    reenableTried = false;
    if (!imuWasHealthy) {
      Serial.println("IMU streaming: all three report types received");
      imuWasHealthy = true;
    }
  } else {
    imuWasHealthy = false;
    if (imuReady && !reenableTried &&
        now - lastHealthy >= IMU_REENABLE_MS &&
        now - lastReportRequest >= IMU_REENABLE_MS) {
      Serial.println("IMU report missing; re-requesting once");
      reenableTried = true;
      enableImuReports();
      now = millis();
    }
    // No repeated begin() or unsafe sh2_close() calls. A clean reboot
    // resets the driver and pulses the existing GPIO 25 RST wire again.
    if (IMU_AUTO_RESTART && now - lastHealthy >= IMU_RESTART_MS) {
      Serial.println("IMU still missing data; restarting ESP32");
      delay(100);
      ESP.restart();
    }
  }
  if (now - lastImuStatus >= 1000) {
    if (!fresh || IMU_DEBUG_COUNTS) {
      Serial.printf("IMU reports/interval: Rotation=%lu Accel=%lu Gyro=%lu\n",
                    reportCount[0], reportCount[1], reportCount[2]);
    }
    for (int i = 0; i < 3; i++) reportCount[i] = 0;
    lastImuStatus = now;
  }
#endif
}

// ---------- Setup ----------
void setup() {
  Serial.begin(115200);
  delay(100);
  Serial.printf("Boot, reset reason: %d\n", (int)esp_reset_reason());   // NEW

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

  // NEW: watchdog on the loop() task
  esp_task_wdt_config_t wdtConfig = {
    .timeout_ms = WDT_TIMEOUT_MS,
    .idle_core_mask = 0,
    .trigger_panic = true
  };
  if (esp_task_wdt_reconfigure(&wdtConfig) != ESP_OK) {
    esp_task_wdt_init(&wdtConfig);
  }
  esp_err_t wdtResult = esp_task_wdt_add(NULL);
  if (wdtResult != ESP_OK) {
    Serial.printf("Watchdog task registration: %d\n", (int)wdtResult);
  }

#if USE_IMU
  // Start reports after BLE setup, avoiding an IMU backlog during BLE startup.
  startImu();
#endif
}

// ---------- Loop ----------
// Packet: F1..F10, 5 contact combinations,
// qw,qx,qy,qz, ax,ay,az, gx,gy,gz
// (25 CSV values)

void loop() {
  esp_task_wdt_reset();
  delay(1); // yield; IMU polling is paced separately

  updateImu();   // at most one I2C service per 20 ms (plus transaction time)

  unsigned long now = millis();

  if (now - lastSend < PERIOD_MS) return;

  lastSend = now;

#if USE_IMU
  // Keep the original complete-packet policy: do not publish stale or
  // partially initialized IMU samples as valid training data.
  if (!imuDataFresh(now)) return;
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

    if (written < 0 || written >= (int)sizeof(buf) - len)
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

    if (written < 0 || written >= (int)sizeof(buf) - len)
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

    if (written < 0 || written >= (int)sizeof(buf) - len)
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
