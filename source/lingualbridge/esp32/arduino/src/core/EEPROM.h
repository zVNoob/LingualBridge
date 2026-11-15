// EEPROM.h -- Arduino-style EEPROM emulation in the ESP32-C3's SPI flash (the chip the program is
// stored on), through the flash routines in the chip's mask ROM. Same API as the ESP32 Arduino core:
//
//   EEPROM.begin(512);              // RAM copy of up to 4084 bytes, loaded from flash; false on failure
//   EEPROM.begin(512, 64 * 1024);   // same, placed 64 KB into the free flash
//   EEPROM.write(0, 42); EEPROM.put(4, someStruct);
//   EEPROM.commit();                // write the RAM copy to flash (nothing persists until then)
//   uint8_t v = EEPROM.read(0);     EEPROM.get(4, someStruct);
//
// Storage: 8 sectors of 4 KB (32 KB) at flashFreeStart() + offset. flashFreeStart() is the first
// sector after the program image, marked in link.ld (_flash_free_start). esptool write-flash only
// erases what it writes, so the data survives reflashing -- unless the program grows into it: give
// an offset that leaves room for growth if the data must outlive program changes.
// (`esptool erase-flash` wipes it.) Each commit goes to the next sector in turn, header written
// last: a power cut during commit leaves the previous copy, and wear is spread 8 ways
// (~100k erases per sector -> ~800k commits).
//
// Raw access is also available (flashRead/flashWrite/flashErase below): flash bits only go
// 1 -> 0 on write, erase sets a whole 4 KB sector back to 0xFF. Erase and write are refused below
// flashFreeStart() (the program); reads work anywhere. Mind the EEPROM's 32 KB when using both.
#pragma once
#include "Arduino.h"

constexpr uint32_t FLASH_SIZE         = 4u << 20;
constexpr uint32_t FLASH_SECTOR       = 4096;
constexpr uint32_t EEPROM_SECTORS     = 8;

// the free flash after the program image, from link.ld
uint32_t flashFreeStart();
uint32_t flashFreeEnd();

// Raw flash. addr/len multiples of 4 for read/write; return true on success.
bool flashErase(uint32_t sector);                                  // sector = addr / 4096
bool flashWrite(uint32_t addr, const void * src, uint32_t len);
bool flashRead(uint32_t addr, void * dst, uint32_t len);

class EEPROMClass {
public:
    // size: 1..4084 bytes. offset: bytes from flashFreeStart(), a multiple of 4096. false when the size
    // or offset is invalid, the 32 KB do not fit in the free flash, or out of memory.
    bool    begin(size_t size, uint32_t offset = 0);
    uint32_t address() const          { return base_; }   // flash address of the storage (0 before begin)
    void    end();                    // commit, then free the RAM copy
    bool    commit();                 // no-op (true) when nothing changed
    uint8_t read(int addr) const      { return in(addr) ? data_[addr] : 0; }
    void    write(int addr, uint8_t v) { if (in(addr) && data_[addr] != v) { data_[addr] = v; dirty_ = true; } }
    void    update(int addr, uint8_t v) { write(addr, v); }
    size_t  length() const            { return size_; }
    uint8_t & operator[](int addr)    { dirty_ = true; return in(addr) ? data_[addr] : dummy_; }   // assume a write
    uint32_t commits() const          { return seq_; }   // how many commits this storage has seen

    template <class T> T & get(int addr, T & v) const {
        if (in(addr) && addr + sizeof(T) <= size_) memcpy(&v, data_ + addr, sizeof(T));
        return v;
    }
    template <class T> const T & put(int addr, const T & v) {
        if (in(addr) && addr + sizeof(T) <= size_ && memcmp(data_ + addr, &v, sizeof(T))) {
            memcpy(data_ + addr, &v, sizeof(T)); dirty_ = true;
        }
        return v;
    }
private:
    bool in(int a) const { return data_ && a >= 0 && (size_t)a < size_; }
    uint8_t * data_ = nullptr;
    size_t    size_ = 0;
    bool      dirty_ = false;
    uint32_t  base_ = 0;              // flash address of the first of the EEPROM_SECTORS sectors
    uint32_t  seq_ = 0, slot_ = 0;    // last committed copy: sequence number and sector index
    uint8_t   dummy_ = 0;
};
extern EEPROMClass EEPROM;
