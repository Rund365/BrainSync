// FSR raw check: prints the pure analogRead of both FSRs, ~1000 times a second, no filter, no thresholds.
// Upload to the SENDER ESP32 (the shoe board) over USB, Serial Monitor or Serial Plotter at 921600 baud.
// Pins as in step_detection_sketch.ino: right FSR = GPIO 33, left FSR = GPIO 32.
// Each line: right:<0..4095> left:<0..4095>   (Arduino Serial Plotter draws both)
// Every second also: # 1s  right min..max  left min..max   (to read the range without the plotter)
// Afterwards flash step_detection_sketch back onto the sender.

const int RIGHT_PIN = 33;
const int LEFT_PIN = 32;
const uint32_t PERIOD_US = 1000;   // 1 kHz

void setup() {
  Serial.begin(921600);
  analogReadResolution(12);         // 0..4095, the same as the step detector
  pinMode(RIGHT_PIN, INPUT);
  pinMode(LEFT_PIN, INPUT);
  delay(300);
  Serial.println("# FSR raw check: right = GPIO 33, left = GPIO 32, 1 kHz");
}

void loop() {
  static uint32_t next = micros();
  static uint32_t secStart = millis();
  static int rMin = 4095, rMax = 0, lMin = 4095, lMax = 0;

  while ((int32_t)(micros() - next) < 0) {}
  next += PERIOD_US;

  int r = analogRead(RIGHT_PIN);
  int l = analogRead(LEFT_PIN);
  Serial.printf("right:%d left:%d x:0 y:4096\n", r, l);

  if (r < rMin) rMin = r;
  if (r > rMax) rMax = r;
  if (l < lMin) lMin = l;
  if (l > lMax) lMax = l;
  if (millis() - secStart >= 1000) {
    Serial.printf("# 1s  right %d..%d  left %d..%d\n", rMin, rMax, lMin, lMax);
    rMin = lMin = 4095; rMax = lMax = 0;
    secStart += 1000;
  }
}
