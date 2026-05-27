#include <Wire.h>
#include <LiquidCrystal_I2C.h>

// LCD 주소는 보통 0x27 또는 0x3F
LiquidCrystal_I2C lcd(0x27, 16, 2);

// 74HC595 pins
const int dataPin = 8;    // DS, pin14
const int clockPin = 11;  // SH_CP, pin11
const int latchPin = 12;  // ST_CP, pin12

// Slide switch
const int modePin = 3;

// Potentiometers
const int potThr = A0;
const int potNms = A1;
const int potBri = A2;
const int potBlur = A3;

// LED physical mapping:
// LED1=QD(pin3), LED2=QE(pin4), LED3=QF(pin5),
// LED4=QG(pin6), LED5=QH(pin7), LED6=QA(pin15)
const byte ledBits[6] = {
  B00001000, // LED1: Normal
  B00010000, // LED2: Sickle
  B00100000, // LED3: WBC
  B01000000, // LED4: Platelets
  B10000000, // LED5: Review
  B00000001  // LED6: Active
};

int normalCount = 0;
int sickleCount = 0;
int wbcCount = 0;
int plateletCount = 0;
int reviewFlag = 0;

unsigned long lastSend = 0;
unsigned long lastLcd = 0;

void write595(byte value) {
  digitalWrite(latchPin, LOW);
  shiftOut(dataPin, clockPin, MSBFIRST, value);
  digitalWrite(latchPin, HIGH);
}

void setLeds(bool normal, bool sickle, bool wbc, bool platelet, bool review, bool active) {
  byte pattern = 0;

  if (normal)   pattern |= ledBits[0];
  if (sickle)   pattern |= ledBits[1];
  if (wbc)      pattern |= ledBits[2];
  if (platelet) pattern |= ledBits[3];
  if (review)   pattern |= ledBits[4];
  if (active)   pattern |= ledBits[5];

  write595(pattern);
}

float mapFloat(int x, int inMin, int inMax, float outMin, float outMax) {
  return (float)(x - inMin) * (outMax - outMin) / (float)(inMax - inMin) + outMin;
}

void parsePythonMessage(String msg) {
  msg.trim();

  // Expected:
  // N=12,S=3,W=1,P=8,REVIEW=1

  int nIndex = msg.indexOf("N=");
  int sIndex = msg.indexOf("S=");
  int wIndex = msg.indexOf("W=");
  int pIndex = msg.indexOf("P=");
  int rIndex = msg.indexOf("REVIEW=");

  if (nIndex >= 0) normalCount = msg.substring(nIndex + 2).toInt();
  if (sIndex >= 0) sickleCount = msg.substring(sIndex + 2).toInt();
  if (wIndex >= 0) wbcCount = msg.substring(wIndex + 2).toInt();
  if (pIndex >= 0) plateletCount = msg.substring(pIndex + 2).toInt();
  if (rIndex >= 0) reviewFlag = msg.substring(rIndex + 7).toInt();
}

void showThresholdGauge(int rawThr) {
  byte pattern = 0;

  // rawThr: 0~1023
  // 6 LED gauge
  // 가변저항이 끝까지 1023까지 안 올라가는 경우가 많아서 기준을 약간 낮게 잡음
  int level = 0;

  if (rawThr >= 80)  level = 1;
  if (rawThr >= 220) level = 2;
  if (rawThr >= 360) level = 3;
  if (rawThr >= 500) level = 4;
  if (rawThr >= 640) level = 5;
  if (rawThr >= 780) level = 6;

  level = constrain(level, 0, 6);

  for (int i = 0; i < level; i++) {
    pattern |= ledBits[i];
  }

  write595(pattern);
}

void setup() {
  Serial.begin(115200);

  pinMode(dataPin, OUTPUT);
  pinMode(clockPin, OUTPUT);
  pinMode(latchPin, OUTPUT);
  pinMode(modePin, INPUT_PULLUP);

  write595(0);

  lcd.init();
  lcd.backlight();

  lcd.setCursor(0, 0);
  lcd.print("Blood Cell AI");
  lcd.setCursor(0, 1);
  lcd.print("Controller OK");

  setLeds(false, false, false, false, false, true);
  delay(1000);
}

void loop() {
  int rawThr = analogRead(potThr);
  int rawNms = analogRead(potNms);
  int rawBri = analogRead(potBri);
  int rawBlur = analogRead(potBlur);

  float threshold = mapFloat(rawThr, 0, 1023, 0.05, 0.90);
  float nms = mapFloat(rawNms, 0, 1023, 0.10, 0.90);
  int brightness = map(rawBri, 0, 1023, -80, 80);
  int blur = map(rawBlur, 0, 1023, 0, 15);

  int mode = digitalRead(modePin) == LOW ? 1 : 0;

  showThresholdGauge(rawThr);

  // Send control values to Python every 100ms
  if (millis() - lastSend > 100) {
    lastSend = millis();

    Serial.print("THR=");
    Serial.print(threshold, 2);
    Serial.print(",NMS=");
    Serial.print(nms, 2);
    Serial.print(",BRI=");
    Serial.print(brightness);
    Serial.print(",BLUR=");
    Serial.print(blur);
    Serial.print(",MODE=");
    Serial.println(mode);
  }

  // Receive result from Python
  if (Serial.available()) {
    String msg = Serial.readStringUntil('\n');
    parsePythonMessage(msg);
  }

  // Update LCD every 300ms
  if (millis() - lastLcd > 300) {
    lastLcd = millis();

    lcd.clear();

    lcd.setCursor(0, 0);
    lcd.print("T:");
    lcd.print(threshold, 2);
    lcd.print(" N:");
    lcd.print(nms, 2);

    lcd.setCursor(0, 1);
    lcd.print("N");
    lcd.print(normalCount);
    lcd.print(" S");
    lcd.print(sickleCount);
    lcd.print(" W");
    lcd.print(wbcCount);
    lcd.print(" P");
    lcd.print(plateletCount);
  }
}