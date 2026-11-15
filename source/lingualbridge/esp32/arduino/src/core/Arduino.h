// Arduino.h -- a small Arduino-style API for the bare-metal ESP32-C3 (no ESP-IDF, no Arduino core).
//
// Provided: GPIO::pinMode / digitalWrite / digitalRead / pulseIn / shiftIn / shiftOut, millis / micros / delay (sleeps the core: wfi until a timer alarm) / delayMicroseconds (spins),
// random / randomSeed, interrupts / noInterrupts, the math and bit
// helpers (min, max, abs, constrain, map, sq, bit, bitRead, lowByte, ...), and Serial over the
// built-in USB Serial/JTAG (the same port used for flashing; the baud rate is ignored).
// Heap: malloc / calloc / realloc / free / aligned_alloc and new / delete, 128 KB (heap.cpp).
// new returns nullptr when out of memory (no exceptions), as on AVR Arduino; a container that
// runs out of memory resets the chip. C library: picolibc; C++: libstdc++ (std::vector, map, ...).
// Also: GPIO::attachInterrupt, GPIO::analogWrite (PWM), GPIO::analogRead, setCpuFrequencyMhz.
// Not provided: tone, String, Wire / SPI, a hardware UART.
//
// Pins: GPIO 0-10 and 20-21. 11-17 are the SPI flash, 18-19 the USB port (writes to those are
// ignored). 2, 8 and 9 are boot strapping pins: usable, but keep 9 high at reset.
#pragma once
#include <stddef.h>
#include <stdint.h>
// The C and C++ libraries: picolibc (string, math, stdio -- stdout/stdin are Serial) and GNU
// libstdc++ (all containers and algorithms). Exceptions are off: what would throw resets the chip.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <new>

// ── heap (heap.cpp): 128 KB, link.ld HEAP; set up by the startup code before global constructors ──
extern "C" {
void * malloc(size_t n);
void * calloc(size_t count, size_t size);
void * realloc(void * p, size_t n);
void   free(void * p);
void   __heap_init();       // startup only (Arduino.cpp): one free block over the whole region
}
size_t freeHeap();          // bytes free in total
size_t largestFreeBlock();  // biggest single allocation that would succeed now

// No macros: constants are constexpr, the helpers constexpr functions. Pin constants are in GPIO.
constexpr int DEC = 10;     // number bases for Serial.print
constexpr int HEX = 16;
constexpr int OCT = 8;
constexpr int BIN = 2;

constexpr double PI         = 3.1415926535897932384626433832795;
constexpr double HALF_PI    = 1.5707963267948966192313216916398;
constexpr double TWO_PI     = 6.283185307179586476925286766559;
constexpr double DEG_TO_RAD = 0.017453292519943295769236907684886;
constexpr double RAD_TO_DEG = 57.295779513082320876798154814105;

typedef uint8_t  byte;
typedef bool     boolean;
typedef uint16_t word;

// ── math and bits ───────────────────────────────────────────────────────────
// plain auto: returns by value (decltype(a < b ? a : b) would be a reference to a parameter)
template <class T, class U> constexpr auto min(T a, U b) { return a < b ? a : b; }
template <class T, class U> constexpr auto max(T a, U b) { return a > b ? a : b; }
template <class T> constexpr T abs(T x) { return x < 0 ? -x : x; }
template <class T, class L, class H> constexpr T constrain(T x, L lo, H hi) { return x < lo ? lo : (x > hi ? hi : x); }
template <class T> constexpr T sq(T x) { return x * x; }
constexpr long map(long x, long in_min, long in_max, long out_min, long out_max) {
    return (x - in_min) * (out_max - out_min) / (in_max - in_min) + out_min;
}
constexpr double radians(double deg) { return deg * DEG_TO_RAD; }
constexpr double degrees(double rad) { return rad * RAD_TO_DEG; }
constexpr unsigned long bit(unsigned b) { return 1UL << b; }
template <class T> constexpr int  bitRead(T v, unsigned b) { return (int)((v >> b) & 0x01); }
template <class T> constexpr void bitSet(T & v, unsigned b) { v = (T)(v | ((T)1 << b)); }
template <class T> constexpr void bitClear(T & v, unsigned b) { v = (T)(v & ~((T)1 << b)); }
template <class T> constexpr void bitWrite(T & v, unsigned b, bool x) { x ? bitSet(v, b) : bitClear(v, b); }
template <class T> constexpr uint8_t lowByte(T w) { return (uint8_t)(w & 0xff); }
template <class T> constexpr uint8_t highByte(T w) { return (uint8_t)((w >> 8) & 0xff); }
constexpr const char * F(const char * s) { return s; }   // strings already live in RAM here

// ── pins: GPIO::pinMode(0, GPIO::OUTPUT), GPIO::digitalWrite(0, GPIO::HIGH), ... ──
// (`using namespace GPIO;` in a sketch brings back the plain Arduino names)
namespace GPIO {
constexpr uint8_t LOW  = 0;
constexpr uint8_t HIGH = 1;
constexpr uint8_t INPUT          = 0x01;   // bit 0: input enabled
constexpr uint8_t OUTPUT         = 0x03;
constexpr uint8_t INPUT_PULLUP   = 0x05;
constexpr uint8_t INPUT_PULLDOWN = 0x09;
constexpr uint8_t LSBFIRST = 0;            // bit order for shiftIn / shiftOut
constexpr uint8_t MSBFIRST = 1;

void pinMode(uint8_t pin, uint8_t mode);
void digitalWrite(uint8_t pin, uint8_t val);
int  digitalRead(uint8_t pin);
unsigned long pulseIn(uint8_t pin, uint8_t state, unsigned long timeout_us = 1000000UL);
void    shiftOut(uint8_t data_pin, uint8_t clock_pin, uint8_t bit_order, uint8_t val);
uint8_t shiftIn(uint8_t data_pin, uint8_t clock_pin, uint8_t bit_order);

// Pin interrupts. The handler runs in interrupt context: keep it short, no malloc/new/containers
// (the heap is not interrupt-safe), share data through volatile or std::atomic. The first attach
// turns interrupts on globally. ONLOW / ONHIGH fire continuously while the level holds.
constexpr uint8_t RISING  = 1;
constexpr uint8_t FALLING = 2;
constexpr uint8_t CHANGE  = 3;
constexpr uint8_t ONLOW   = 4;
constexpr uint8_t ONHIGH  = 5;
void attachInterrupt(uint8_t pin, void (*handler)(), uint8_t mode);
void attachInterruptArg(uint8_t pin, void (*handler)(void *), void * arg, uint8_t mode);
void detachInterrupt(uint8_t pin);
constexpr uint8_t digitalPinToInterrupt(uint8_t pin) { return pin; }

// PWM (LEDC, 6 channels: up to 6 pins at once), one shared frequency and resolution, clocked from
// the crystal so it does not follow the CPU speed. Default 1 kHz, 8 bit (0..255; 255 = always on).
// pinMode() on the pin stops it.
void analogWrite(uint8_t pin, uint32_t value);
bool analogWriteResolution(uint8_t bits);     // 1..14; false if the frequency does not allow it
bool analogWriteFrequency(uint32_t hz);       // false if out of range for the resolution

// ADC1 on GPIO 0-4 (ADC2 on GPIO 5 is not supported: unreliable on the C3). 11 dB attenuation:
// about 0..2.5 V, beyond that it saturates. Self-calibrated against internal ground at first use;
// raw readings, not millivolts (no eFuse calibration curve). Leaves the pin's pull-up/down as set.
int  analogRead(uint8_t pin);                 // -1 for a pin without ADC1
void analogReadResolution(uint8_t bits);      // 1..16, scales the 12-bit result (default 12)
}

// ── CPU clock: 160 MHz from startup (the ROM leaves it at 20) ─────────────────
bool     setCpuFrequencyMhz(uint32_t mhz);    // 160, 80 (PLL) or 40, 20, 10 (crystal)
uint32_t getCpuFrequencyMhz();
uint32_t getApbFrequency();                   // peripheral bus: 80 MHz on the PLL

// ── time (system timer, 16 MHz) ─────────────────────────────────────────────
unsigned long millis();
unsigned long micros();
void delay(unsigned long ms);
void delayMicroseconds(unsigned int us);
// Sleep (wfi) until an interrupt -- a pin with attachInterrupt, a byte from the USB host -- or
// max_ms, whichever is first. For event loops: handle what is pending, then idle(time to the next
// deadline). Returns at once if an interrupt was handled since the last idle() returned.
void idle(unsigned long max_ms);
void yield();

// ── misc ────────────────────────────────────────────────────────────────────
long random(long max);
long random(long min, long max);
void randomSeed(unsigned long seed);
inline void interrupts()   { __asm__ volatile("csrsi mstatus, 8"); }
inline void noInterrupts() { __asm__ volatile("csrci mstatus, 8"); }

// ── Serial (USB Serial/JTAG) ────────────────────────────────────────────────
class UsbSerial {
public:
    void begin(unsigned long baud = 0, int config = 0) { (void)baud; (void)config; }
    void end() {}
    explicit operator bool() const { return true; }
    int  available();
    int  read();                 // -1 when nothing is waiting
    int  peek();
    void flush();                // send what is buffered now
    size_t write(uint8_t c);
    size_t write(const uint8_t * buf, size_t n);
    size_t write(const char * s);

    size_t print(const char * s)                     { return write(s); }
    size_t print(char c)                             { return write((uint8_t)c); }
    size_t print(unsigned char v, int base = DEC)    { return print((unsigned long)v, base); }
    size_t print(int v, int base = DEC)              { return print((long)v, base); }
    size_t print(unsigned int v, int base = DEC)     { return print((unsigned long)v, base); }
    size_t print(long v, int base = DEC);
    size_t print(unsigned long v, int base = DEC);
    size_t print(long long v, int base = DEC);
    size_t print(unsigned long long v, int base = DEC);
    size_t print(double v, int digits = 2);
    size_t print(bool v)                             { return write(v ? "true" : "false"); }
    size_t println()                                 { return write("\r\n"); }
    template <class T> size_t println(T v)           { size_t n = print(v); return n + println(); }
    template <class T> size_t println(T v, int arg)  { size_t n = print(v, arg); return n + println(); }
private:
    size_t put(uint8_t c);       // queue one byte, no flush
    size_t put_u64(unsigned long long v, int base);
    int peeked_ = -1;
};
extern UsbSerial Serial;

// The sketch is a plain `int main()`: the startup code (Arduino.cpp) clears .bss, stops the
// watchdogs, sets up the timer interrupt delay() sleeps on, runs global constructors, then calls it.
// If main returns, the core idles. There is no setup()/loop().
