// Example: count boots in flash. Copy over src/main.cpp (or into src/) and `make flash monitor`.
#include "Arduino.h"
#include "EEPROM.h"

int main() {
  if (!EEPROM.begin(16)) {              // first free sector after the program (link.ld)
    for (;;) { Serial.println("EEPROM.begin failed"); delay(1000); }
  }
  uint32_t boots;
  EEPROM.get(0, boots);
  if (boots == 0xFFFFFFFF) boots = 0;   // never written: erased flash reads as 0xFF
  boots++;
  EEPROM.put(0, boots);
  EEPROM.commit();                      // ~35 ms: one 4 KB sector erase + write

  for (;;) {
    Serial.print("boot number ");
    Serial.println(boots);
    delay(1000);
  }
}
