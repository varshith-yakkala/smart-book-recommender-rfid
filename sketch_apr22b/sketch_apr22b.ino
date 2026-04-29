#include <SPI.h>
#include <MFRC522.h>
#include <LiquidCrystal.h>

// RFID
#define SS_PIN 10
#define RST_PIN 9
MFRC522 rfid(SS_PIN, RST_PIN);

// LCD
LiquidCrystal lcd(2, 3, 4, 5, 6, 7);

// Buzzer
#define BUZZER 8

String lastUID = "";
unsigned long lastMs = 0;
const unsigned long DEBOUNCE_MS = 2000;

String recs[4]; // book + 3 recs

// 🔔 BEEP
void beep() {
  digitalWrite(BUZZER, HIGH);
  delay(100);
  digitalWrite(BUZZER, LOW);
}

// 🔔 DOUBLE BEEP
void beep2() {
  beep();
  delay(120);
  beep();
}

// 🧠 SMART READABLE SCROLL (AUTO SPEED)
void readableScroll(String text, int startCol) {

  int width = 16 - startCol;

  // If text fits
  if (text.length() <= width) {
    lcd.setCursor(startCol, 1);
    lcd.print(text);
    delay(1800);
    return;
  }

  // Padding
  String padded = "    " + text + "    ";

  // 🔥 AUTO SPEED BASED ON LENGTH
  int len = text.length();
  int speed;

  if (len <= 20) speed = 320;
  else if (len <= 30) speed = 360;
  else speed = 420;

  // 🟢 Initial hold
  lcd.setCursor(startCol, 1);
  lcd.print(padded.substring(0, width));
  delay(1500);

  // 🟡 Smooth scroll
  for (int i = 0; i <= padded.length() - width; i++) {
    lcd.setCursor(startCol, 1);
    lcd.print(padded.substring(i, i + width));
    delay(speed);
  }

  // 🔵 Final pause
  delay(1200);
}

// 🔄 LOADING
void loadingAnim() {
  for(int i=0;i<3;i++){
    lcd.clear();
    lcd.setCursor(0,0);
    lcd.print("Finding");
    for(int j=0;j<=i;j++) lcd.print(".");
    delay(400);
  }
}

// 📚 SHOW BOOK
void showBook(String book) {
  lcd.clear();
  lcd.setCursor(0,0);
  lcd.print("Book:");

  readableScroll(book, 0);

  beep();
  delay(1000);
}

// ⭐ SHOW RECOMMENDATIONS
void showRecs() {

  lcd.clear();
  lcd.print("Top Picks:");
  delay(800);

  loadingAnim();

  for (int i = 1; i <= 3; i++) {

    lcd.clear();

    lcd.setCursor(0,0);
    lcd.print("Rec " + String(i) + "/3");

    lcd.setCursor(0,1);
    lcd.print(">");

    readableScroll(recs[i], 1);

    beep2();
    delay(200);
  }

  lcd.clear();
  lcd.print("Scan Book...");
}

// 🔍 PARSE
bool parseLCD(String data) {
  int i1 = data.indexOf('|');
  int i2 = data.indexOf('|', i1+1);
  int i3 = data.indexOf('|', i2+1);

  if (i1 < 0 || i2 < 0 || i3 < 0) return false;

  recs[0] = data.substring(0, i1);
  recs[1] = data.substring(i1+1, i2);
  recs[2] = data.substring(i2+1, i3);
  recs[3] = data.substring(i3+1);

  return true;
}

void setup() {
  Serial.begin(9600);
  SPI.begin();
  rfid.PCD_Init();

  pinMode(BUZZER, OUTPUT);

  lcd.begin(16,2);
  lcd.print("Scan Book...");
}

void loop() {

  // 🔥 SERIAL RECEIVE
  if (Serial.available()) {
    String incoming = Serial.readStringUntil('\n');
    incoming.trim();

    if (incoming.startsWith("LCD:")) {

      String data = incoming.substring(4);

      if (parseLCD(data)) {
        showBook(recs[0]);
        showRecs();
      } else {
        lcd.clear();
        lcd.print("Data Error");
        beep2();
        delay(1500);
        lcd.clear();
        lcd.print("Scan Book...");
      }
    }

    else if (incoming.startsWith("BUZZ:ERR")) {
      beep2();
    }
  }

  // 🔥 RFID SCAN
  if (!rfid.PICC_IsNewCardPresent() || !rfid.PICC_ReadCardSerial())
    return;

  String uid = "";

  for (byte i = 0; i < rfid.uid.size; i++) {
    if (rfid.uid.uidByte[i] < 0x10) uid += "0";
    uid += String(rfid.uid.uidByte[i], HEX);
  }

  uid.toUpperCase();

  unsigned long now = millis();

  if (uid == lastUID && (now - lastMs) < DEBOUNCE_MS) {
    rfid.PICC_HaltA();
    return;
  }

  lastUID = uid;
  lastMs  = now;

  lcd.clear();
  lcd.setCursor(0,0);
  lcd.print("Scanning...");
  lcd.setCursor(0,1);
  lcd.print(uid.substring(0,16));

  beep();

  Serial.print("UID:");
  Serial.println(uid);

  rfid.PICC_HaltA();
}