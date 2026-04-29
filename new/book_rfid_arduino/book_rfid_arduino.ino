/*
=============================================================
  Smart Book Recommendation System - Arduino Firmware
  Hardware: MFRC522 RFID | 16x2 LCD (parallel) | Buzzer
=============================================================

  WIRING SUMMARY
  ─────────────────────────────────────────────────────────
  RFID MODULE (MFRC522) — USE 3.3V ONLY, NOT 5V!
    SDA (SS) → Pin 10
    SCK      → Pin 13
    MOSI     → Pin 11
    MISO     → Pin 12
    RST      → Pin 9
    GND      → GND
    3.3V     → 3.3V

  LCD 16×2 (Parallel 4-bit mode)
    RS  → Pin 2
    EN  → Pin 3
    D4  → Pin 4
    D5  → Pin 5
    D6  → Pin 6
    D7  → Pin 7
    VSS → GND
    VDD → 5V
    VO  → Potentiometer middle pin (contrast)
    RW  → GND
    LED+→ 5V (via 220 Ω resistor)
    LED-→ GND

  BUZZER (passive or active)
    Positive → Pin 8
    Negative → GND
=============================================================
  PROTOCOL (Arduino ↔ Python via Serial @ 9600 baud)
    Arduino → Python  : "UID:<hex_uid>\n"
    Python  → Arduino : "RECS:<book1line1>|<book1line2>||<book2...>...\n"
                        "ERROR:<message>\n"
=============================================================
*/

#include <SPI.h>
#include <MFRC522.h>
#include <LiquidCrystal.h>

// ── Pin definitions ────────────────────────────────────────
#define RFID_SS_PIN   10
#define RFID_RST_PIN   9
#define BUZZER_PIN     8

// ── LCD: RS, EN, D4, D5, D6, D7 ──────────────────────────
LiquidCrystal lcd(2, 3, 4, 5, 6, 7);

// ── RFID ──────────────────────────────────────────────────
MFRC522 rfid(RFID_SS_PIN, RFID_RST_PIN);

// ── State ─────────────────────────────────────────────────
String serialBuffer = "";
bool   waitingForRec = false;

// ─────────────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);

  // Initialise RFID
  SPI.begin();
  rfid.PCD_Init();

  // Initialise LCD (16 columns, 2 rows)
  lcd.begin(16, 2);
  showSplash();

  // Buzzer
  pinMode(BUZZER_PIN, OUTPUT);
  digitalWrite(BUZZER_PIN, LOW);

  Serial.println("READY");
}

// ─────────────────────────────────────────────────────────
void loop() {
  // ── 1. Poll RFID ─────────────────────────────────────
  if (!waitingForRec && rfid.PICC_IsNewCardPresent() && rfid.PICC_ReadCardSerial()) {
    String uid = readUID();
    rfid.PICC_HaltA();
    rfid.PCD_StopCrypto1();

    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("Scanned UID:");
    lcd.setCursor(0, 1);
    lcd.print(uid.substring(0, 16));  // First 16 chars on LCD

    // Send UID to Python
    Serial.println("UID:" + uid);
    waitingForRec = true;
    beep(100);   // Short confirmation beep
  }

  // ── 2. Read Python response from Serial ──────────────
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\n') {
      processResponse(serialBuffer);
      serialBuffer = "";
    } else {
      serialBuffer += c;
    }
  }
}

// ─────────────────────────────────────────────────────────
//  Read RFID UID as uppercase hex string
// ─────────────────────────────────────────────────────────
String readUID() {
  String uid = "";
  for (byte i = 0; i < rfid.uid.size; i++) {
    if (rfid.uid.uidByte[i] < 0x10) uid += "0";
    uid += String(rfid.uid.uidByte[i], HEX);
  }
  uid.toUpperCase();
  return uid;
}

// ─────────────────────────────────────────────────────────
//  Process incoming message from Python
//  Formats:
//    RECS:<l1>|<l2>||<l1>|<l2>||<l1>|<l2>
//    ERROR:<msg>
// ─────────────────────────────────────────────────────────
void processResponse(String msg) {
  waitingForRec = false;
  msg.trim();

  if (msg.startsWith("RECS:")) {
    // ── Parse and display recommendations ────────────
    String data = msg.substring(5);   // strip "RECS:"
    displayRecommendations(data);

  } else if (msg.startsWith("ERROR:")) {
    // ── Show error on LCD + long buzzer ──────────────
    String errMsg = msg.substring(6);
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("  !! ERROR !!   ");
    lcd.setCursor(0, 1);
    lcd.print(errMsg.substring(0, 16));
    beep(600);   // Long error beep

  } else {
    // Unknown message — ignore
  }
}

// ─────────────────────────────────────────────────────────
//  Display top-3 recommendations cycling on LCD
//  Input: "BOOK1_L1|BOOK1_L2||BOOK2_L1|BOOK2_L2||..."
// ─────────────────────────────────────────────────────────
void displayRecommendations(String data) {
  // Split books by "||"
  String books[3];
  int    bookCount = 0;
  int    pos = 0;

  while (pos < data.length() && bookCount < 3) {
    int sep = data.indexOf("||", pos);
    if (sep == -1) {
      books[bookCount++] = data.substring(pos);
      break;
    }
    books[bookCount++] = data.substring(pos, sep);
    pos = sep + 2;
  }

  // Cycle through each book (each shown for 3 seconds)
  for (int i = 0; i < bookCount; i++) {
    lcd.clear();
    lcd.setCursor(0, 0);
    lcd.print("Rec ");
    lcd.print(i + 1);
    lcd.print(" of ");
    lcd.print(bookCount);
    lcd.print(":");

    // Split "Line1|Line2"
    int pipePos = books[i].indexOf('|');
    String line1 = (pipePos >= 0) ? books[i].substring(0, pipePos)  : books[i];
    String line2 = (pipePos >= 0) ? books[i].substring(pipePos + 1) : "";

    // Show book title on row 0 (scrolled if needed)
    scrollIfNeeded(0, line1);
    delay(2000);

    // Show author on row 1
    lcd.setCursor(0, 1);
    lcd.print(line2.substring(0, 16));
    delay(3000);
  }

  // Final "done" message
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(" Scan next book ");
  lcd.setCursor(0, 1);
  lcd.print("  for more recs ");

  beep(80); delay(100); beep(80);   // Double-beep = done
}

// ─────────────────────────────────────────────────────────
//  Scroll text on LCD row if text > 16 chars
// ─────────────────────────────────────────────────────────
void scrollIfNeeded(int row, String text) {
  text.trim();
  if (text.length() <= 16) {
    lcd.setCursor(0, row);
    lcd.print(text);
    return;
  }
  // Scroll the text once
  String padded = text + "    ";   // trailing spaces for clean exit
  for (int i = 0; i <= (int)(padded.length() - 16); i++) {
    lcd.setCursor(0, row);
    lcd.print(padded.substring(i, i + 16));
    delay(350);
  }
}

// ─────────────────────────────────────────────────────────
//  Splash screen shown on boot
// ─────────────────────────────────────────────────────────
void showSplash() {
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(" Book Recommend ");
  lcd.setCursor(0, 1);
  lcd.print("  System v1.0   ");
  delay(2000);
  lcd.clear();
  lcd.setCursor(0, 0);
  lcd.print(" Scan a book to ");
  lcd.setCursor(0, 1);
  lcd.print("   get started  ");
}

// ─────────────────────────────────────────────────────────
//  Buzzer helper — duration in milliseconds
// ─────────────────────────────────────────────────────────
void beep(int durationMs) {
  tone(BUZZER_PIN, 1000, durationMs);   // 1 kHz tone
  delay(durationMs + 10);
  noTone(BUZZER_PIN);
}
