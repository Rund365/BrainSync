/*
 * Hardware pin check for the BrainSync sender (after Tom's hardware upgrade).
 *
 * Upload to the SENDER ESP32, Serial Monitor at 115200 baud.
 * It does not change anything on the board; it only looks for what is connected and compares it
 * with what step_detection_sketch.ino expects:
 *   FSR right = GPIO 33, FSR left = GPIO 32 (analog)
 *   IMU_ONE_BUS 1: both BNO055 on SDA 21 / SCL 22, right at 0x28, left at 0x29
 *   buttons: DOWN = GPIO 25, UP = GPIO 26 (to GND, INPUT_PULLUP)
 *   receiverMac in the sender sketch = FC:B4:67:F4:58:A8
 *
 * WARNING: uploading this replaces the firmware that is on the board now (Tom's).
 * Back it up first if you may need it again (esptool read_flash).
 *
 * What it prints:
 *   1. chip model and this board's MAC
 *   2. I2C: every SDA/SCL pin pair where a BNO055 answers (0x28 or 0x29), with its chip ID
 *   3. a live FSR table (every analog pin) for 20 s: press the RIGHT heel, then the LEFT heel;
 *      the pin whose value jumps is that FSR
 *   4. button pins 25/26 (press each)
 *   5. a summary: matches the sender sketch or not
 */
#include <Wire.h>
#include <WiFi.h>

// Expected wiring (copied from ESP32/step_detection_sketch/step_detection_sketch.ino)
const int EXP_FSR_RIGHT = 33;
const int EXP_FSR_LEFT = 32;
const int EXP_SDA = 21;
const int EXP_SCL = 22;
const uint8_t EXP_ADDR_RIGHT = 0x28;
const uint8_t EXP_ADDR_LEFT = 0x29;
const int BUTTON_DOWN = 25;
const int BUTTON_UP = 26;

const uint8_t BNO055_CHIP_ID = 0xA0;
const uint32_t I2C_HZ = 100000;  // same as the sender sketch

// GPIOs that can drive I2C on a classic ESP32. Left out: 6-11 (flash), 1/3 (USB serial),
// 34-39 (input only), 0/2/5/12/15 (boot strapping pins).
const int I2C_PINS[] = {4, 13, 14, 16, 17, 18, 19, 21, 22, 23, 25, 26, 27, 32, 33};
const int N_I2C = sizeof(I2C_PINS) / sizeof(I2C_PINS[0]);

// Analog pins. ADC2 pins (4, 13, 14, 25, 26, 27) work here because WiFi stays off.
const int ADC_PINS[] = {32, 33, 34, 35, 36, 39, 4, 13, 14, 25, 26, 27};
const int N_ADC = sizeof(ADC_PINS) / sizeof(ADC_PINS[0]);

struct Found { int sda, scl; uint8_t addr, id; };
Found found[8];
int nFound = 0;

bool probe(uint8_t addr, uint8_t &id) {
  Wire.beginTransmission(addr);
  if (Wire.endTransmission() != 0) return false;
  id = 0;
  Wire.beginTransmission(addr);
  Wire.write(0x00);  // BNO055 CHIP_ID register
  if (Wire.endTransmission(false) == 0 && Wire.requestFrom(addr, (uint8_t)1) == 1) id = Wire.read();
  return true;
}

void scanI2C() {
  Serial.println("\n[2] I2C: looking for BNO055 (0x28 / 0x29) on every SDA/SCL pin pair...");
  for (int i = 0; i < N_I2C; i++) {
    for (int j = 0; j < N_I2C; j++) {
      if (i == j) continue;
      int sda = I2C_PINS[i], scl = I2C_PINS[j];
      Wire.begin(sda, scl, I2C_HZ);
      Wire.setTimeOut(10);
      for (uint8_t addr = 0x28; addr <= 0x29; addr++) {
        uint8_t id;
        if (probe(addr, id) && nFound < 8) {
          found[nFound++] = {sda, scl, addr, id};
          Serial.printf("  FOUND: SDA %d / SCL %d, address 0x%02X, chip ID 0x%02X%s\n",
                        sda, scl, addr, id, id == BNO055_CHIP_ID ? " (BNO055)" : " (NOT a BNO055)");
        }
      }
      Wire.end();
    }
  }
  if (nFound == 0) Serial.println("  nothing answers on any pair (IMUs unpowered, or on pins not in the list)");
}

int fsrRight = -1, fsrLeft = -1;

// Watches all analog pins for `seconds` and returns the pin that changed the most.
int watchAnalog(const char *what, int seconds) {
  int lo[N_ADC], hi[N_ADC];
  for (int k = 0; k < N_ADC; k++) { lo[k] = 4095; hi[k] = 0; pinMode(ADC_PINS[k], INPUT); }
  Serial.printf("\n  >>> %s now (%d s) <<<\n", what, seconds);
  uint32_t end = millis() + seconds * 1000UL, nextPrint = 0;
  while (millis() < end) {
    for (int k = 0; k < N_ADC; k++) {
      int v = analogRead(ADC_PINS[k]);
      lo[k] = min(lo[k], v); hi[k] = max(hi[k], v);
    }
    if (millis() >= nextPrint) {
      nextPrint = millis() + 1000;
      for (int k = 0; k < N_ADC; k++) Serial.printf("G%d=%4d ", ADC_PINS[k], analogRead(ADC_PINS[k]));
      Serial.println();
    }
    delay(5);
  }
  int best = -1, bestRange = 0;
  for (int k = 0; k < N_ADC; k++) {
    if (ADC_PINS[k] == BUTTON_DOWN || ADC_PINS[k] == BUTTON_UP) continue;
    int r = hi[k] - lo[k];
    if (r > bestRange) { bestRange = r; best = ADC_PINS[k]; }
  }
  if (bestRange < 500) {
    Serial.printf("  no pin changed by more than 500 (biggest: GPIO %d, %d): FSR not found\n", best, bestRange);
    return -1;
  }
  Serial.printf("  => %s: GPIO %d (range %d)\n", what, best, bestRange);
  return best;
}

void checkButtons() {
  Serial.println("\n[4] Buttons: press DOWN, then UP, within 10 s...");
  pinMode(BUTTON_DOWN, INPUT_PULLUP);
  pinMode(BUTTON_UP, INPUT_PULLUP);
  bool down = false, up = false;
  uint32_t end = millis() + 10000;
  while (millis() < end && !(down && up)) {
    if (digitalRead(BUTTON_DOWN) == LOW && !down) { down = true; Serial.println("  DOWN (GPIO 25) pressed"); }
    if (digitalRead(BUTTON_UP) == LOW && !up) { up = true; Serial.println("  UP (GPIO 26) pressed"); }
    delay(10);
  }
  if (!down) Serial.println("  DOWN (GPIO 25): no press seen");
  if (!up) Serial.println("  UP (GPIO 26): no press seen");
}

bool haveImu(uint8_t addr) {
  for (int k = 0; k < nFound; k++)
    if (found[k].sda == EXP_SDA && found[k].scl == EXP_SCL && found[k].addr == addr && found[k].id == BNO055_CHIP_ID)
      return true;
  return false;
}

void summary() {
  Serial.println("\n[5] SUMMARY vs step_detection_sketch.ino");
  bool r = haveImu(EXP_ADDR_RIGHT), l = haveImu(EXP_ADDR_LEFT);
  Serial.printf("  IMU right  0x28 on 21/22: %s\n", r ? "OK" : "MISSING");
  Serial.printf("  IMU left   0x29 on 21/22: %s\n", l ? "OK" : "MISSING");
  Serial.printf("  FSR right  GPIO 33: %s (found GPIO %d)\n", fsrRight == EXP_FSR_RIGHT ? "OK" : "DIFFERENT", fsrRight);
  Serial.printf("  FSR left   GPIO 32: %s (found GPIO %d)\n", fsrLeft == EXP_FSR_LEFT ? "OK" : "DIFFERENT", fsrLeft);
  if (r && l && fsrRight == EXP_FSR_RIGHT && fsrLeft == EXP_FSR_LEFT)
    Serial.println("  => wiring matches. Our sender sketch should work (check the receiver MAC).");
  else
    Serial.println("  => wiring differs: send this output to Claude before flashing step_detection_sketch.");
}

// The box is closed (no access to EN/RESET), so the check waits for a key from the Serial Monitor
// instead of running once at boot, and can be run again the same way.
void waitForKey() {
  while (Serial.available()) Serial.read();
  while (!Serial.available()) {
    Serial.println("Type any letter in the Serial Monitor and press Enter to start the check...");
    for (int i = 0; i < 30 && !Serial.available(); i++) delay(100);
  }
  while (Serial.available()) Serial.read();
}

void runCheck() {
  nFound = 0;
  Serial.println("\n===== BrainSync hardware pin check =====");

  WiFi.mode(WIFI_STA);
  Serial.printf("\n[1] Chip: %s rev %d, cores %d\n", ESP.getChipModel(), ESP.getChipRevision(), ESP.getChipCores());
  Serial.printf("  This board's MAC: %s\n", WiFi.macAddress().c_str());
  Serial.println("  Sender sketch sends to receiver MAC FC:B4:67:F4:58:A8 (check it matches Tom's receiver)");
  WiFi.mode(WIFI_OFF);  // ADC2 pins need WiFi off

  scanI2C();

  Serial.println("\n[3] FSR: keep both feet OFF the ground / heels unloaded unless told to press");
  fsrRight = watchAnalog("PRESS AND RELEASE THE RIGHT HEEL a few times", 10);
  fsrLeft = watchAnalog("PRESS AND RELEASE THE LEFT HEEL a few times", 10);

  checkButtons();
  summary();
  Serial.println("\nDone.");
}

void setup() {
  Serial.begin(115200);
  delay(1500);  // BNO055 needs ~650 ms after power-up
}

void loop() {
  waitForKey();
  runCheck();
}
