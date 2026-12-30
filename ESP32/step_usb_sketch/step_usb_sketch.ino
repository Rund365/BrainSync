// Sender + receiver in ONE ESP32, connected to the PC by USB (no ESP-NOW, no receiver board).
//
// The sender part is step_detection_sketch.ino (FSR steps, two BNO055 IMUs, buttons) unchanged,
// except that each message goes into a local queue instead of esp_now_send(). The receiver part
// is step_receiver_sketch.ino's packet handling, which prints the same protocol-2 lines on the
// USB serial port at 921600 baud. So the PC (main.py, gui_app.py, music, logging) sees exactly
// what it sees from the real receiver: pick the sender's COM port in the app.
//
// Two differences from the two-board setup:
//  1. The PC reboots this board every time it opens the port, so the weight calibration is
//     saved in flash (Preferences) and loaded at boot. Run "Calibrate weight" in the app once.
//  2. No boot calibration (it would block the first seconds, when the PC sends its handshake).
//     Until "Calibrate weight" has been run once, the default thresholds below are used.
//
// Protocol 2, see protocol_v2.h (identical copy of the other two sketch folders).
#include <esp_timer.h>
#include <Wire.h>
#include <Preferences.h>
#include "protocol_v2.h"

const uint32_t BAUD = 921600;  // same as the receiver sketch (server/utils/hardware/comms.py BAUD)

// ======================= SENDER PART (from step_detection_sketch.ino) =======================

// Pins:
const int RIGHT_PIN = 33;
const int LEFT_PIN = 32;
const int DOWN_BUTTON = 25;
const int UP_BUTTON = 26;

// IMU wiring: both IMUs on one I2C bus, right at 0x28, left at 0x29, SDA 21 / SCL 22
// (checked on Tom's new hardware 06.12: "IMU left ok, right ok").
const int IMU_SDA = 21;
const int IMU_SCL = 22;
const uint8_t LEFT_ADDR = 0x29;
const uint8_t RIGHT_ADDR = 0x28;

// Foot ID's:
const uint8_t RIGHT = 1;
const uint8_t LEFT = 2;

// ---------------- BNO055 ----------------
// Register map: Bosch BNO055 datasheet, section 4
const uint8_t BNO055_CHIP_ID = 0xA0;
const uint8_t REG_CHIP_ID = 0x00;
const uint8_t REG_PAGE_ID = 0x07;
const uint8_t REG_ACC_DATA = 0x08;  // 18 bytes: accel x,y,z, mag x,y,z, gyro x,y,z (int16 LE)
const uint8_t REG_SYS_STATUS = 0x39;
const uint8_t REG_UNIT_SEL = 0x3B;
const uint8_t REG_OPR_MODE = 0x3D;
const uint8_t REG_PWR_MODE = 0x3E;
const uint8_t REG_ACC_CONFIG = 0x08;    // page 1
const uint8_t REG_GYR_CONFIG_0 = 0x0A;  // page 1
const uint8_t REG_GYR_CONFIG_1 = 0x0B;  // page 1
const uint8_t MODE_CONFIG = 0x00;
const uint8_t MODE_ACCGYRO = 0x05;  // raw accel + gyro, no fusion: ranges are ours to set
const uint8_t ACC_16G_125HZ = 0x13;
const uint8_t GYR_2000DPS_116HZ = 0x10;
const uint8_t UNITS_MS2_DPS = 0x00;  // 1 m/s² = 100 LSB, 1 dps = 16 LSB

const uint32_t I2C_HZ = 100000;
const uint16_t I2C_TIMEOUT_MS = 20;
const uint32_t IMU_PERIOD_US = 10000;  // 100 Hz
const uint32_t STATUS_EVERY = 100;     // samples, = once per second
const uint8_t IMU_MAX_FAILS = 10;
const uint32_t IMU_RETRY_MS = 2000;

class ImuFoot {
  public:
    TwoWire &bus;
    int sda, scl;
    uint8_t addr;
    bool ok = false;
    uint8_t failStreak = 0;
    uint32_t errors = 0;
    uint8_t sys = 255;
    uint32_t nextRetryMs = 0;
    ImuFoot(TwoWire &b, int sdaPin, int sclPin, uint8_t address)
      : bus(b), sda(sdaPin), scl(sclPin), addr(address) {}
};

ImuFoot imuLeft(Wire, IMU_SDA, IMU_SCL, LEFT_ADDR);
ImuFoot imuRight(Wire, IMU_SDA, IMU_SCL, RIGHT_ADDR);  // same bus
TaskHandle_t imuTaskHandle = nullptr;
volatile bool imuStreaming = true;

// Step detection tuning (defaults until "Calibrate weight" has been run once)
int thresholdRight = 1200;
int thresholdLeft = 1200;
int baselineRight = 0;
int baselineLeft = 0;
const float PRESSURE_BUFFER_PERCENT = 0.55;
int pressureBufferRight = 540;
int pressureBufferLeft = 540;

const uint32_t REFRACTORY_MS = 120;

uint32_t lastStepTime = 0;
uint32_t lastStepSentTime = 0;
bool leftFlag = false;
bool rightFlag = false;

uint16_t seqStep = 0, seqLift = 0, seqBtn = 0, seqCmd = 0, seqPong = 0;  // loop()
uint16_t seqImu = 0, seqStatus = 0;                                       // IMU task

// Commands from the PC (were: from the receiver over ESP-NOW)
struct PendingCmd {
  MsgCmd msg;
  uint32_t rx_us;
};
QueueHandle_t cmdQueue;

// Buttons
const uint32_t DEBOUNCE_MS = 25;
const uint32_t FIRST_REPEAT_DELAY_MS = 200;
const uint32_t REPEAT_RATE_MS = 60;

struct Button {
  int pin;
  bool stable = HIGH;
  bool lastRaw = HIGH;
  uint32_t tChange = 0;
  uint32_t tPress = 0;
  uint32_t tRepeat = 0;
  Button() = default;
  explicit Button(int p) : pin(p) {}
};

Button buttonUp(UP_BUTTON);
Button buttonDown(DOWN_BUTTON);

Preferences prefs;

// ---------------- Local link (replaces ESP-NOW) ----------------
// Every message the sender part produces goes into this queue; loop() hands it to the
// receiver part, which prints it. Thread-safe: the IMU task and loop() both send.
struct RxPacket {
  uint8_t len;
  uint8_t data[250];
};
const int RX_QUEUE_DEPTH = 48;  // > 1 s of IMU batches, covers the 1 s weight calibration
QueueHandle_t rxQueue;
volatile uint32_t rxCount = 0;
volatile uint32_t rxOverflows = 0;

inline uint32_t nowUs() {
  return (uint32_t)esp_timer_get_time();
}

inline void sendMsg(const void *msg, size_t len) {
  if (len > sizeof(RxPacket::data)) return;
  RxPacket p;
  p.len = (uint8_t)len;
  memcpy(p.data, msg, len);
  rxCount++;
  if (xQueueSend(rxQueue, &p, 0) != pdTRUE) rxOverflows++;
}

void saveCalibration() {
  prefs.putInt("thrR", thresholdRight);
  prefs.putInt("thrL", thresholdLeft);
  prefs.putInt("bufR", pressureBufferRight);
  prefs.putInt("bufL", pressureBufferLeft);
}

bool loadCalibration() {
  if (!prefs.isKey("thrR")) return false;
  thresholdRight = prefs.getInt("thrR", thresholdRight);
  thresholdLeft = prefs.getInt("thrL", thresholdLeft);
  pressureBufferRight = prefs.getInt("bufR", pressureBufferRight);
  pressureBufferLeft = prefs.getInt("bufL", pressureBufferLeft);
  return true;
}

// Calibration: sample both FSRs, set per-sensor thresholds (unchanged from the sender sketch).
// Its text lines are not protocol lines; the PC ignores them (sensor_stream.py: UNKNOWN).
int calibrateWeight(uint16_t samples = 200, uint16_t delayMs = 5, int margin = 150, int minThresh = 300) {
  long sumR = 0, sumL = 0;
  Serial.println("Calibrating... Stand normally on both sensors.");
  for (uint16_t i = 0; i < samples; i++) {
    sumR += analogRead(RIGHT_PIN);
    sumL += analogRead(LEFT_PIN);
    delay(delayMs);
  }
  int avgR = sumR / samples;
  int avgL = sumL / samples;
  baselineRight = avgR;
  baselineLeft = avgL;
  thresholdRight = max(minThresh, avgR - margin);
  thresholdLeft = max(minThresh, avgL - margin);
  pressureBufferRight = max(200, (int)(thresholdRight * PRESSURE_BUFFER_PERCENT));
  pressureBufferLeft = max(200, (int)(thresholdLeft * PRESSURE_BUFFER_PERCENT));
  saveCalibration();
  Serial.printf("Right sensor - baseline: %d, threshold: %d, buffer: %d\n", avgR, thresholdRight, pressureBufferRight);
  Serial.printf("Left sensor - baseline: %d, threshold: %d, buffer: %d\n", avgL, thresholdLeft, pressureBufferLeft);
  return (thresholdRight + thresholdLeft) / 2;
}

void sendControlAck(uint8_t cmd, int16_t arg) {
  MsgCmd resp{};
  fillHeader(resp.h, MSG_CMD, seqCmd++, nowUs());
  resp.cmd = cmd;
  resp.arg = arg;
  sendMsg(&resp, sizeof(resp));
}

void processControlIfPending() {
  PendingCmd p;
  while (xQueueReceive(cmdQueue, &p, 0) == pdTRUE) {
    if (p.msg.cmd == CMD_CAL_WEIGHT) {
      int margin = (int)p.msg.arg;
      if (margin <= 0) margin = 150;
      int newThresh = calibrateWeight(200, 5, margin);
      sendControlAck(CMD_CAL_WEIGHT, (int16_t)newThresh);
    } else if (p.msg.cmd == CMD_IMU_STREAM) {
      imuStreaming = p.msg.arg != 0;
      sendControlAck(CMD_IMU_STREAM, imuStreaming ? 1 : 0);
    } else if (p.msg.cmd == CMD_TIME_PING) {
      MsgPong pong{};
      fillHeader(pong.h, MSG_TIME_PONG, seqPong++, p.rx_us);
      pong.ping_id = (uint16_t)p.msg.arg;
      sendMsg(&pong, sizeof(pong));
    } else {
      sendControlAck(p.msg.cmd, (int16_t)-1);
    }
  }
}

int lowPass(int raw, int &state) {
  state = (state * 3 + raw) / 4;
  return state;
}

bool debouncedPressed(Button &b, uint32_t now) {
  bool raw = digitalRead(b.pin);
  if (raw != b.lastRaw) { b.lastRaw = raw; b.tChange = now; }
  if (now - b.tChange >= DEBOUNCE_MS) b.stable = raw;
  return (b.stable == LOW);
}

int8_t accelStep(uint32_t heldMs) {
  if (heldMs >= 2500) return 5;
  if (heldMs >= 1000) return 2;
  return 1;
}

void sendBpmDelta(int8_t delta) {
  MsgBpmDelta m{};
  fillHeader(m.h, MSG_BPM_DELTA, seqBtn++, nowUs());
  m.delta = delta;
  sendMsg(&m, sizeof(m));
}

void handleButton(Button &b, int8_t dir, uint32_t now) {
  bool pressed = debouncedPressed(b, now);
  if (pressed && b.tPress == 0) {
    b.tPress = now;
    b.tRepeat = now;
    sendBpmDelta(dir * 1);
    return;
  }
  if (!pressed && b.tPress != 0) {
    b.tPress = 0;
    return;
  }
  if (pressed && b.tPress != 0) {
    uint32_t held = now - b.tPress;
    if (held >= FIRST_REPEAT_DELAY_MS && (now - b.tRepeat) >= REPEAT_RATE_MS) {
      sendBpmDelta(dir * accelStep(held));
      b.tRepeat = now;
    }
  }
}

void sendLift(uint8_t foot, int fsr, uint32_t t_us) {
  MsgLift m{};
  fillHeader(m.h, MSG_LIFT, seqLift++, t_us);
  m.foot = foot;
  m.fsr = (uint16_t)fsr;
  sendMsg(&m, sizeof(m));
}

// ---------------- IMU (own task) ----------------
bool bnoWrite(ImuFoot &f, uint8_t reg, uint8_t value) {
  f.bus.beginTransmission(f.addr);
  f.bus.write(reg);
  f.bus.write(value);
  return f.bus.endTransmission() == 0;
}

bool bnoRead(ImuFoot &f, uint8_t reg, uint8_t *buf, uint8_t n) {
  f.bus.beginTransmission(f.addr);
  f.bus.write(reg);
  if (f.bus.endTransmission(false) != 0) return false;
  if (f.bus.requestFrom(f.addr, n) != n) return false;
  for (uint8_t i = 0; i < n; i++) buf[i] = f.bus.read();
  return true;
}

bool bnoConfigure(ImuFoot &f) {
  uint8_t id = 0, mode = 0;
  if (!bnoRead(f, REG_CHIP_ID, &id, 1) || id != BNO055_CHIP_ID) return false;
  if (!bnoWrite(f, REG_OPR_MODE, MODE_CONFIG)) return false;
  delay(25);
  bool ok = bnoWrite(f, REG_PAGE_ID, 1)
            && bnoWrite(f, REG_ACC_CONFIG, ACC_16G_125HZ)
            && bnoWrite(f, REG_GYR_CONFIG_0, GYR_2000DPS_116HZ)
            && bnoWrite(f, REG_GYR_CONFIG_1, 0x00)
            && bnoWrite(f, REG_PAGE_ID, 0)
            && bnoWrite(f, REG_UNIT_SEL, UNITS_MS2_DPS)
            && bnoWrite(f, REG_PWR_MODE, 0x00)
            && bnoWrite(f, REG_OPR_MODE, MODE_ACCGYRO);
  if (!ok) return false;
  delay(20);
  return bnoRead(f, REG_OPR_MODE, &mode, 1) && mode == MODE_ACCGYRO;
}

void busStart(ImuFoot &f) {
  f.bus.begin(f.sda, f.scl, I2C_HZ);
  f.bus.setTimeOut(I2C_TIMEOUT_MS);
}

void busRecover(ImuFoot &f) {
  f.bus.end();
  pinMode(f.sda, INPUT_PULLUP);
  pinMode(f.scl, OUTPUT_OPEN_DRAIN);
  for (int i = 0; i < 9; i++) {
    digitalWrite(f.scl, LOW);
    delayMicroseconds(5);
    digitalWrite(f.scl, HIGH);
    delayMicroseconds(5);
  }
  busStart(f);
}

bool imuRead(ImuFoot &f, ImuRaw &out) {
  uint8_t b[18];
  if (!f.ok || !bnoRead(f, REG_ACC_DATA, b, sizeof(b))) {
    f.errors++;
    if (f.ok && ++f.failStreak >= IMU_MAX_FAILS) {
      f.ok = false;
      f.nextRetryMs = millis();
    }
    return false;
  }
  f.failStreak = 0;
  out.ax = (int16_t)(b[0] | (b[1] << 8));
  out.ay = (int16_t)(b[2] | (b[3] << 8));
  out.az = (int16_t)(b[4] | (b[5] << 8));
  out.gx = (int16_t)(b[12] | (b[13] << 8));
  out.gy = (int16_t)(b[14] | (b[15] << 8));
  out.gz = (int16_t)(b[16] | (b[17] << 8));
  return true;
}

void imuRecoverIfDue(ImuFoot &f) {
  uint32_t now = millis();
  if (f.ok || (int32_t)(now - f.nextRetryMs) < 0) return;
  f.nextRetryMs = now + IMU_RETRY_MS;
  busRecover(f);
  f.ok = bnoConfigure(f);
  f.failStreak = 0;
}

void readSysStatus(ImuFoot &f) {
  uint8_t sys = 255;
  if (!f.ok || !bnoRead(f, REG_SYS_STATUS, &sys, 1)) sys = 255;
  f.sys = sys;
}

void sendStatus() {
  readSysStatus(imuLeft);
  readSysStatus(imuRight);
  MsgStatus m{};
  fillHeader(m.h, MSG_STATUS, seqStatus++, nowUs());
  m.i2c_err_left = imuLeft.errors;
  m.i2c_err_right = imuRight.errors;
  m.sys_left = imuLeft.sys;
  m.sys_right = imuRight.sys;
  m.fw = FIRMWARE_VERSION;
  sendMsg(&m, sizeof(m));
}

void imuTick(void *) {
  xTaskNotifyGive(imuTaskHandle);
}

void imuTask(void *) {
  busStart(imuLeft);  // one bus for both IMUs
  delay(700);         // BNO055 boot time after power-on
  imuLeft.ok = bnoConfigure(imuLeft);
  imuRight.ok = bnoConfigure(imuRight);
  Serial.printf("IMU left %s, right %s\n", imuLeft.ok ? "ok" : "MISSING", imuRight.ok ? "ok" : "MISSING");

  esp_timer_create_args_t timerArgs = {};
  timerArgs.callback = imuTick;
  timerArgs.name = "imu";
  esp_timer_handle_t timer;
  esp_timer_create(&timerArgs, &timer);
  esp_timer_start_periodic(timer, IMU_PERIOD_US);

  MsgImuBatch batch{};
  uint8_t n = 0;
  uint32_t samples = 0;
  for (;;) {
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
    ImuSample &s = batch.s[n];
    memset(&s, 0, sizeof(s));
    s.t_us = nowUs();
    if (imuRead(imuLeft, s.left)) s.valid |= 1;
    if (imuRead(imuRight, s.right)) s.valid |= 2;
    if (++n == IMU_BATCH_N) {
      if (imuStreaming) {
        fillHeader(batch.h, MSG_IMU_BATCH, seqImu++, batch.s[0].t_us);
        batch.n = n;
        sendMsg(&batch, sizeof(batch));
      }
      n = 0;
    }
    if (++samples % STATUS_EVERY == 0) sendStatus();
    imuRecoverIfDue(imuLeft);
    imuRecoverIfDue(imuRight);
  }
}

void senderLoop() {
  uint32_t now = millis();
  uint32_t tUs = nowUs();

  processControlIfPending();

  bool upRaw = (digitalRead(UP_BUTTON) == LOW);
  bool downRaw = (digitalRead(DOWN_BUTTON) == LOW);
  if (!(upRaw && downRaw)) {
    handleButton(buttonUp, +1, now);
    handleButton(buttonDown, -1, now);
  }

  static int rState = 0, lState = 0;
  int rightFsr = lowPass(analogRead(RIGHT_PIN), rState);
  int leftFsr = lowPass(analogRead(LEFT_PIN), lState);

  if (rightFlag && rightFsr <= thresholdRight - pressureBufferRight) {
    rightFlag = false;
    sendLift(RIGHT, rightFsr, tUs);
  }
  if (leftFlag && leftFsr <= thresholdLeft - pressureBufferLeft) {
    leftFlag = false;
    sendLift(LEFT, leftFsr, tUs);
  }

  bool stepDetected = false;
  uint8_t stepFootId = 0;
  int triggeredFsr = 0;
  if (!rightFlag && rightFsr > thresholdRight) {
    rightFlag = true;
    stepDetected = true;
    stepFootId = RIGHT;
    triggeredFsr = rightFsr;
  }
  if (!leftFlag && leftFsr > thresholdLeft) {
    leftFlag = true;
    stepDetected = true;
    stepFootId = LEFT;
    triggeredFsr = leftFsr;
  }

  if (stepDetected && (now - lastStepSentTime) >= REFRACTORY_MS) {
    lastStepSentTime = now;
    MsgStep p{};
    fillHeader(p.h, MSG_STEP, seqStep++, tUs);
    p.interval_ms = now - lastStepTime;
    lastStepTime = now;
    p.foot = stepFootId;
    p.fsr = (uint16_t)triggeredFsr;
    sendMsg(&p, sizeof(p));
  }
}

// ===================== RECEIVER PART (from step_receiver_sketch.ino) ======================

int smoothingWindow = 3;
int updateStride = 1;
bool sessionActive = false;
bool sessionStarted = false;
bool sessionStarting = true;
int stepCounter = 0;
float lastCalculatedBPM = 0.0;

#define MAX_WINDOW_SIZE 20

class StepBuffer {
  private:
    uint32_t intervals[MAX_WINDOW_SIZE];
    int count = 0;
    int head = 0;
  public:
    void add(uint32_t intervalMS) {
      intervals[head] = intervalMS;
      head = (head + 1) % MAX_WINDOW_SIZE;
      if (count < MAX_WINDOW_SIZE) count++;
    }
    float getAverageBPM(int n) {
      int effectiveN = (n < count) ? n : count;
      if (effectiveN == 0) return 0.0;
      uint32_t totalInterval = 0;
      int currentIdx = head;
      for (int i = 0; i < effectiveN; i++) {
        currentIdx = (currentIdx - 1 + MAX_WINDOW_SIZE) % MAX_WINDOW_SIZE;
        totalInterval += intervals[currentIdx];
      }
      float avg = (float)totalInterval / effectiveN;
      if (avg == 0) return 0.0;
      return 60000.0 / avg;
    }
    void clear() { count = 0; head = 0; }
    void trimToSize(int newSize) { if (newSize < count) count = newSize; }
};

StepBuffer stepHistory;

uint32_t badLength = 0;
uint32_t badVersion = 0;
unsigned long nextRxStat = 0;
uint16_t cmdSeq = 0;
char line[200];

// Was: esp_now_send to the sender. Now: straight into the sender part's command queue.
bool sendControl(uint8_t cmd, int16_t arg) {
  PendingCmd p{};
  fillHeader(p.msg.h, MSG_CMD, cmdSeq++, nowUs());
  p.msg.cmd = cmd;
  p.msg.arg = arg;
  p.rx_us = nowUs();
  return xQueueSend(cmdQueue, &p, 0) == pdTRUE;
}

int commandArg(const String &command, int fallback) {
  int commaIndex = command.indexOf(',');
  if (commaIndex == -1) return fallback;
  return command.substring(commaIndex + 1).toInt();
}

void handleReset() {
  sessionStarting = true;
  sessionActive = false;
  Serial.println("ACK,RESET");
}

void handleStart(unsigned long now) {
  if (!sessionStarting) return;
  stepHistory.clear();
  sessionStarting = false;
  sessionStarted = true;
  sessionActive = true;
  stepCounter = 0;
  lastCalculatedBPM = 0.0;
  nextRxStat = now + 1000;
  Serial.println("ACK,START");
}

void handleSetWindow(const String &command) {
  int val = commandArg(command, -1);
  if (val > 0 && val <= MAX_WINDOW_SIZE) {
    smoothingWindow = val;
    if (updateStride > smoothingWindow) updateStride = smoothingWindow;
    stepHistory.trimToSize(smoothingWindow);
    Serial.print("ACK,WINDOW,");
    Serial.println(smoothingWindow);
  }
}

void handleSetStride(const String &command) {
  int val = commandArg(command, -1);
  if (val > 0 && val <= smoothingWindow) {
    updateStride = val;
    Serial.print("ACK,STRIDE,");
    Serial.println(updateStride);
  }
}

void handleCalibrateWeight(const String &command) {
  int margin = commandArg(command, 150);
  if (margin <= 0) margin = 150;
  bool ok = sendControl(CMD_CAL_WEIGHT, (int16_t)margin);
  Serial.println(ok ? "ACK,CAL_WEIGHT" : "ERR,CAL_WEIGHT");
  Serial.println("ACK,CAL_WEIGHT,DISPATCHED");
}

void handleImuStream(const String &command) {
  int val = commandArg(command, -1);
  if (val != 0 && val != 1) return;
  if (!sendControl(CMD_IMU_STREAM, (int16_t)val)) Serial.println("ERR,IMU_STREAM");
}

void handlePing(const String &command) {
  int id = commandArg(command, -1);
  if (id < 0) return;
  if (!sendControl(CMD_TIME_PING, (int16_t)id)) Serial.println("ERR,PING");
}

void handleCommand(const String &command, unsigned long now) {
  if (command == "RESET") {
    handleReset();
  } else if (command == "START") {
    handleStart(now);
  } else if (command == "VERSION") {
    Serial.print("ACK,VERSION,");
    Serial.println(PROTOCOL_VERSION);
  } else if (command.startsWith("SET_WINDOW,")) {
    handleSetWindow(command);
  } else if (command.startsWith("SET_STRIDE,")) {
    handleSetStride(command);
  } else if (command.startsWith("CAL_WEIGHT")) {
    handleCalibrateWeight(command);
  } else if (command.startsWith("IMU_STREAM,")) {
    handleImuStream(command);
  } else if (command.startsWith("PING,")) {
    handlePing(command);
  }
}

void processSerialCommands(unsigned long now) {
  static String pending;
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\n') {
      pending.trim();
      if (pending.length()) handleCommand(pending, now);
      pending = "";
    } else if (pending.length() < 64) {
      pending += c;
    }
  }
}

void handleStep(const MsgStep &m) {
  uint32_t interval;
  float bpm;
  if (sessionStarted) {
    sessionStarted = false;
    interval = 0;
    bpm = 0.0;
  } else {
    interval = m.interval_ms;
    stepHistory.add(interval);
    stepCounter++;
    if (stepCounter % updateStride == 0) {
      bpm = stepHistory.getAverageBPM(smoothingWindow);
      lastCalculatedBPM = bpm;
    } else {
      bpm = lastCalculatedBPM;
    }
  }
  float instantBPM = interval > 0 ? 60000.0 / interval : 0.0;
  formatStepLine(line, sizeof(line), m, interval, instantBPM, bpm);
  Serial.println(line);
}

void handleCmdReply(const MsgCmd &m) {
  if (m.cmd == CMD_CAL_WEIGHT) {
    if (m.arg >= 0) {
      Serial.print("ACK,CAL_WEIGHT,");
      Serial.println((int)m.arg);
    } else {
      Serial.println("ERR,CAL_WEIGHT");
    }
  } else if (m.cmd == CMD_IMU_STREAM) {
    Serial.print("ACK,IMU_STREAM,");
    Serial.println((int)m.arg);
  } else {
    Serial.print("ERR,UNKNOWN_CMD,");
    Serial.println((int)m.cmd);
  }
}

void handlePacket(const RxPacket &p) {
  PacketCheck check = checkPacket(p.data, p.len);
  if (check == PKT_BAD_VERSION) { badVersion++; return; }
  if (check == PKT_BAD_LENGTH) { badLength++; return; }

  switch (p.data[0]) {
    case MSG_BPM_DELTA: {
      MsgBpmDelta m;
      memcpy(&m, p.data, sizeof(m));
      Serial.print("BTN,");
      Serial.println((int)m.delta);
      break;
    }
    case MSG_CMD: {
      MsgCmd m;
      memcpy(&m, p.data, sizeof(m));
      handleCmdReply(m);
      break;
    }
    case MSG_TIME_PONG: {
      MsgPong m;
      memcpy(&m, p.data, sizeof(m));
      formatPongLine(line, sizeof(line), m);
      Serial.println(line);
      break;
    }
    case MSG_STEP: {
      if (!sessionActive) break;
      MsgStep m;
      memcpy(&m, p.data, sizeof(m));
      handleStep(m);
      break;
    }
    case MSG_LIFT: {
      if (!sessionActive) break;
      MsgLift m;
      memcpy(&m, p.data, sizeof(m));
      formatLiftLine(line, sizeof(line), m);
      Serial.println(line);
      break;
    }
    case MSG_IMU_BATCH: {
      if (!sessionActive) break;
      MsgImuBatch m;
      memcpy(&m, p.data, sizeof(m));
      uint8_t n = m.n <= IMU_BATCH_N ? m.n : IMU_BATCH_N;
      for (uint8_t i = 0; i < n; i++) {
        formatImuLine(line, sizeof(line), m.h.seq, m.s[i]);
        Serial.println(line);
      }
      break;
    }
    case MSG_STATUS: {
      if (!sessionActive) break;
      MsgStatus m;
      memcpy(&m, p.data, sizeof(m));
      formatStatusLine(line, sizeof(line), m);
      Serial.println(line);
      break;
    }
  }
}

void receiverLoop() {
  unsigned long now = millis();
  processSerialCommands(now);

  RxPacket p;
  while (xQueueReceive(rxQueue, &p, 0) == pdTRUE) handlePacket(p);

  if (sessionActive && (long)(now - nextRxStat) >= 0) {
    nextRxStat = now + 1000;
    snprintf(line, sizeof(line), "RXSTAT,%lu,%lu,%lu,%lu", (unsigned long)rxCount,
             (unsigned long)rxOverflows, (unsigned long)badLength, (unsigned long)badVersion);
    Serial.println(line);
  }
}

// ======================================= SETUP / LOOP =======================================
void setup() {
  Serial.setTxBufferSize(4096);  // IMU lines come in bursts of 5
  Serial.begin(BAUD);

  pinMode(RIGHT_PIN, INPUT);
  pinMode(LEFT_PIN, INPUT);
  pinMode(DOWN_BUTTON, INPUT_PULLUP);
  pinMode(UP_BUTTON, INPUT_PULLUP);

  cmdQueue = xQueueCreate(4, sizeof(PendingCmd));
  rxQueue = xQueueCreate(RX_QUEUE_DEPTH, sizeof(RxPacket));

  prefs.begin("brainsync", false);
  if (loadCalibration()) {
    Serial.printf("USB mode. Saved weight calibration: right %d, left %d\n", thresholdRight, thresholdLeft);
  } else {
    Serial.println("USB mode. No weight calibration saved yet: run 'Calibrate weight' in the app once.");
  }

  // Above loop() (priority 1) on the same core: I2C waits let the FSR loop run meanwhile
  xTaskCreatePinnedToCore(imuTask, "imu", 4096, nullptr, 3, &imuTaskHandle, 1);
}

void loop() {
  senderLoop();
  receiverLoop();
}
