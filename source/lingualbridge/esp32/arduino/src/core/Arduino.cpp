// Arduino.cpp -- implementation of Arduino.h for the bare-metal ESP32-C3, plus the startup code.
// Registers per the ESP32-C3 Technical Reference Manual.
#include "Arduino.h"

namespace {
inline volatile uint32_t & R(uint32_t addr) { return *(volatile uint32_t *)addr; }   // a peripheral register
constexpr uint32_t GPIO_BASE = 0x60004000;
constexpr uint32_t IOMUX     = 0x60009000;
constexpr uint32_t SYST      = 0x60023000;
constexpr uint32_t USB_EP1   = 0x60043000;
constexpr uint32_t USB_CONF  = 0x60043004;
constexpr uint32_t RNG_DATA  = 0x600260B0;
constexpr uint32_t WDT_KEY   = 0x50D83AA1u;
constexpr uint32_t INTMTX    = 0x600C2000;   // interrupt matrix (INTERRUPT_CORE0)
constexpr uint32_t SRC_SYSTIMER_TARGET0 = 37; // peripheral interrupt source
constexpr uint32_t CPU_INT_TIMER = 1;         // CPU interrupt line it is routed to
constexpr uint32_t SRC_GPIO = 16;             // GPIO interrupt source
constexpr uint32_t CPU_INT_GPIO = 2;
constexpr uint32_t SRC_USB = 26;              // USB Serial/JTAG: a packet from the host arrived
constexpr uint32_t CPU_INT_USB = 3;
constexpr uint32_t USB_INT_ENA = 0x60043010, USB_INT_CLR = 0x60043014, USB_RECV_PKT = 1u << 2;
constexpr uint32_t SYSTEM    = 0x600C0000;   // clocks and resets
}

// ── startup ─────────────────────────────────────────────────────────────────
extern "C" {
extern uint32_t _bss, _ebss;
extern void (*__init_array_start[])(), (*__init_array_end[])();
void __arduino_main();
int main();
__attribute__((naked, section(".text.start"))) void _start() {
    // gp: picolibc addresses small data relative to it (linker relaxation); set it before anything else
    __asm__(".option push\n.option norelax\nla gp, __global_pointer$\n.option pop\n"
            "la sp, _stack_top\n j __arduino_main\n");
}
extern uint8_t __tls_base[], __tbss_start[], __tbss_size[];
}

// ── C / C++ runtime glue (picolibc, libstdc++) ──────────────────────────────
[[noreturn]] static void chip_reset() { R(0x60008000) |= 1u << 31; for (;;) {} }   // RTC_CNTL_OPTIONS0: SW_SYS_RST

extern "C" __attribute__((noreturn)) void _exit(int) { chip_reset(); }   // exit(), abort(), failed assert()

// stdin/stdout/stderr on the USB serial port: printf, puts, getchar ...
static int stdio_put(char c, FILE *) { Serial.write((uint8_t)c); return (uint8_t)c; }
static int stdio_get(FILE *) { int c; while ((c = Serial.read()) < 0) {} return c; }   // blocks, like a terminal
static int stdio_flush(FILE *) { Serial.flush(); return 0; }
// (used: only library code refers to these, which LTO cannot see)
__attribute__((used)) static FILE stdio_serial = FDEV_SETUP_STREAM(stdio_put, stdio_get, stdio_flush, _FDEV_SETUP_RW);
extern "C" {
__attribute__((used)) FILE * const stdin = &stdio_serial;
__attribute__((used)) FILE * const stdout = &stdio_serial;
__attribute__((used)) FILE * const stderr = &stdio_serial;
}


// Exceptions are off (-fno-exceptions): what libstdc++ would throw (vector::at out of range, bad
// alloc in a container, bad std::function call, ...) resets the chip instead. Defining these keeps
// libstdc++'s throwing versions, and with them the whole unwinder, out of the link.
namespace std {
[[noreturn]] void __throw_bad_exception() { chip_reset(); }
[[noreturn]] void __throw_bad_alloc() { chip_reset(); }
[[noreturn]] void __throw_bad_array_new_length() { chip_reset(); }
[[noreturn]] void __throw_bad_cast() { chip_reset(); }
[[noreturn]] void __throw_bad_typeid() { chip_reset(); }
[[noreturn]] void __throw_bad_function_call() { chip_reset(); }
[[noreturn]] void __throw_logic_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_domain_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_invalid_argument(const char *) { chip_reset(); }
[[noreturn]] void __throw_length_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_out_of_range(const char *) { chip_reset(); }
[[noreturn]] void __throw_out_of_range_fmt(const char *, ...) { chip_reset(); }
[[noreturn]] void __throw_runtime_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_range_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_overflow_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_underflow_error(const char *) { chip_reset(); }
[[noreturn]] void __throw_system_error(int) { chip_reset(); }
}
// libstdc++'s prebuilt objects (std::string, shared_ptr, ...) were compiled with exceptions: their
// catch / rethrow / cleanup paths reference the C++ exception runtime and libgcc's unwinder. Nothing
// can throw here, so these never run; defining them keeps ~20 KB of unwinding code out of the image.
extern "C" {
[[noreturn]] void _Unwind_Resume(void *) { chip_reset(); }
int __gxx_personality_v0(...) { chip_reset(); }
void * __cxa_begin_catch(void *) { chip_reset(); }
void __cxa_end_catch() {}
[[noreturn]] void __cxa_rethrow() { chip_reset(); }
[[noreturn]] void __cxa_throw(void *, void *, void (*)(void *)) { chip_reset(); }
void * __cxa_allocate_exception(size_t) { chip_reset(); }
void __cxa_free_exception(void *) {}
}


static void wdt_off() {   // the ROM leaves the watchdogs running; the Arduino core would feed them
    R(0x6001F064) = WDT_KEY; R(0x6001F048) = 1u << 22; R(0x6001F064) = 0;          // TIMG0
    R(0x60020064) = WDT_KEY; R(0x60020048) = 1u << 22; R(0x60020064) = 0;          // TIMG1
    R(0x600080A8) = WDT_KEY; R(0x60008090) = 0; R(0x600080A8) = 0;                 // RTC WDT
    R(0x600080B0) = 0x8F1D312Au; R(0x600080AC) |= 1u << 31; R(0x600080B0) = 0;     // super WDT auto-feed
}

// used: referenced only from asm (or, below, by compiler-made calls): keep under LTO
// Trap vector (mtvec, vectored mode: entry n = interrupt n, entry 0 = exceptions). Interrupts are
// globally off (mstatus.MIE = 0) until GPIO::attachInterrupt turns them on -- delay() only needs the
// timer interrupt pending to end a wfi. Line 1: the delay() alarm (acknowledged), line 2: GPIO
// (dispatched to the attached handlers). An exception resets the chip.
__asm__(".section .text.vectors, \"ax\"\n"
        ".balign 256\n"
        ".global __vectors\n"
        "__vectors:\n"
        ".option push\n.option norvc\n"
        "j __exc_entry\n"
        ".rept 31\nj __irq_entry\n.endr\n"
        ".option pop\n");
namespace GPIO { void dispatch_interrupts(); }
static volatile uint32_t irq_count = 0;                   // handled interrupts, for idle()
extern "C" __attribute__((used, interrupt("machine"))) void __irq_entry() {
    uint32_t cause; __asm__ volatile("csrr %0, mcause" : "=r"(cause));
    switch (cause & 0x1F) {
    case CPU_INT_TIMER: R(SYST + 0x6C) = 1; break;        // SYSTIMER_INT_CLR: target0
    case CPU_INT_GPIO:  GPIO::dispatch_interrupts(); break;
    case CPU_INT_USB:   R(USB_INT_CLR) = USB_RECV_PKT; break;   // the data stays for Serial.read()
    }
    irq_count = irq_count + 1;
}
extern "C" __attribute__((used, noreturn)) void __exc_entry() { chip_reset(); }

static void timer_irq_init() {
    extern char __vectors[];
    __asm__ volatile("csrw mtvec, %0" :: "r"((uintptr_t)__vectors | 1));
    R(INTMTX + 4 * SRC_SYSTIMER_TARGET0) = CPU_INT_TIMER;               // route the alarm to line 1
    R(INTMTX + 0x108) &= ~(1u << CPU_INT_TIMER);                        // CPU_INT_TYPE: level
    R(INTMTX + 0x114 + 4 * CPU_INT_TIMER) = 1;                          // CPU_INT_PRI_1 = 1
    R(INTMTX + 0x194) = 1;                                              // CPU_INT_THRESH: priority >= 1 passes
    R(INTMTX + 0x104) |= 1u << CPU_INT_TIMER;                           // CPU_INT_ENABLE
    // incoming USB serial data: wakes idle() / delay()'s wfi (line 3, priority 1, level)
    R(INTMTX + 4 * SRC_USB) = CPU_INT_USB;
    R(INTMTX + 0x108) &= ~(1u << CPU_INT_USB);
    R(INTMTX + 0x114 + 4 * CPU_INT_USB) = 1;
    R(INTMTX + 0x104) |= 1u << CPU_INT_USB;
    R(USB_INT_CLR) = USB_RECV_PKT;
    R(USB_INT_ENA) |= USB_RECV_PKT;
}

// ── CPU clock ───────────────────────────────────────────────────────────────
// The ROM leaves the CPU on the 40 MHz crystal / 2. The 480 MHz PLL already runs (the USB port
// needs it) and the core voltage is already what ESP-IDF sets for 160 MHz (eFuse dig_dbias + 4),
// so switching is just the clock mux (ESP-IDF rtc_clk_cpu_freq_to_pll_mhz / _to_xtal). The system
// timer (millis, delay), LEDC (crystal-clocked) and USB do not change speed. The APB bus does:
// 80 MHz from the PLL, CPU speed from the crystal.
static uint32_t cpu_mhz = 20;
bool setCpuFrequencyMhz(uint32_t mhz) {
    const uint32_t per = SYSTEM + 0x008, sys = SYSTEM + 0x058;   // CPU_PER_CONF, SYSCLK_CONF
    auto set = [](uint32_t reg, uint32_t shift, uint32_t width, uint32_t v) {
        R(reg) = (R(reg) & ~(((1u << width) - 1) << shift)) | (v << shift);
    };
    if (mhz == 160 || mhz == 80) {
        if (!(R(per) & (1u << 2))) return false;                 // PLL_FREQ_SEL: expect 480 MHz
        set(per, 0, 2, mhz == 160 ? 1 : 0);                      // CPUPERIOD_SEL: 480/3 or 480/6
        set(sys, 0, 10, 0);                                      // PRE_DIV_CNT: /1
        set(sys, 10, 2, 1);                                      // SOC_CLK_SEL: PLL
    } else if (mhz == 40 || mhz == 20 || mhz == 10) {
        set(sys, 0, 10, 0);                                      // divider 1 first (ESP-IDF order)
        set(sys, 0, 10, 40 / mhz - 1);
        set(sys, 10, 2, 0);                                      // SOC_CLK_SEL: crystal
    } else {
        return false;
    }
    cpu_mhz = mhz;
    return true;
}
uint32_t getCpuFrequencyMhz() { return cpu_mhz; }
uint32_t getApbFrequency() { return cpu_mhz >= 80 ? 80000000u : cpu_mhz * 1000000u; }

extern "C" __attribute__((used)) void __arduino_main() {
    for (uint32_t * p = &_bss; p < &_ebss; ++p) *p = 0;
    memset(__tbss_start, 0, (size_t)__tbss_size);       // thread-local storage (errno), one thread
    __asm__ volatile("mv tp, %0" :: "r"(__tls_base));
    wdt_off();
    timer_irq_init();
    setCpuFrequencyMhz(160);              // as the ESP32 Arduino core; setCpuFrequencyMhz() changes it
    __heap_init();                        // before the constructors: they may allocate
    for (auto f = __init_array_start; f < __init_array_end; ++f) (*f)();   // global constructors
    main();                               // the sketch (-ffreestanding: main is an ordinary function)
    for (;;) __asm__ volatile("wfi");     // main returned: idle (nothing will wake the core)
}

// ── time ────────────────────────────────────────────────────────────────────
static uint64_t ticks() {   // systimer unit 0, 16 MHz, 64 bit
    R(SYST + 0x04) = 1u << 30;
    while (!(R(SYST + 0x04) & (1u << 29))) {}
    const uint32_t lo = R(SYST + 0x44), hi = R(SYST + 0x40);
    return ((uint64_t)(hi & 0xFFFFF) << 32) | lo;
}
unsigned long micros() { return (unsigned long)(ticks() / 16); }
unsigned long millis() { return (unsigned long)(ticks() / 16000); }
void delayMicroseconds(unsigned int us) { const uint64_t t0 = ticks(); while (ticks() - t0 < (uint64_t)us * 16) {} }

// Sleep the core (wfi) until the system timer reaches `until`. The comparator's interrupt wakes
// it; with mstatus.MIE = 0 no handler runs (RISC-V: wfi resumes on any pending, enabled interrupt).
// The alarm is set a margin early and the rest is spun, so the end is exact and an alarm that
// lands before the wfi is issued (a comparator only fires on reaching its target) cannot be missed.
static void alarm_arm(uint64_t at) {
    R(SYST + 0x00) &= ~(1u << 24);                        // CONF: TARGET0_WORK_EN off while reprogramming
    R(SYST + 0x34) = 0;                                   // TARGET0_CONF: unit 0, one shot
    R(SYST + 0x1C) = (uint32_t)(at >> 32) & 0xFFFFF;
    R(SYST + 0x20) = (uint32_t)at;
    R(SYST + 0x50) = 1;                                   // COMP0_LOAD
    R(SYST + 0x6C) = 1;                                   // INT_CLR (a stale alarm)
    R(SYST + 0x64) |= 1;                                  // INT_ENA target0
    R(SYST + 0x00) |= 1u << 24;                           // TARGET0_WORK_EN
}
static void alarm_disarm() {
    R(SYST + 0x64) &= ~1u;
    R(SYST + 0x6C) = 1;
    R(SYST + 0x00) &= ~(1u << 24);
}
constexpr uint64_t MARGIN = 16 * 50;                      // 50 us

static void sleep_until(uint64_t until) {
    const uint64_t alarm = until - MARGIN;
    if (until > MARGIN * 2 && ticks() + MARGIN < alarm) {
        alarm_arm(alarm);
        while (ticks() < alarm) {
            if (ticks() + MARGIN / 2 >= alarm) break;     // too close to sleep safely: spin the rest
            __asm__ volatile("wfi");
            R(USB_INT_CLR) = USB_RECV_PKT;                // serial data woke it: not the end of a delay
            if (R(SYST + 0x68) & 1) break;                // INT_RAW: the alarm fired
        }
        alarm_disarm();
    }
    while (ticks() < until) {}
}
void delay(unsigned long ms) { sleep_until(ticks() + (uint64_t)ms * 16000); yield(); }

// Sleep the core until something happens or max_ms passes, whichever is first. Something = any
// interrupt: a pin (attachInterrupt), a byte from the USB host, ... Returns at once if an
// interrupt was handled since the previous idle() returned, so a handler that ran just before
// the call is not slept through. The check and the wfi run with interrupts masked: a pending
// one still ends the wfi (RISC-V), and its handler runs on the way out.
static uint32_t idle_seen = 0;
void idle(unsigned long max_ms) {
    uint32_t m; __asm__ volatile("csrrci %0, mstatus, 8" : "=r"(m));
    if (irq_count == idle_seen) {
        const uint64_t until = ticks() + (uint64_t)max_ms * 16000;
        if (until > ticks() + MARGIN) {
            alarm_arm(until);
            if (!(R(SYST + 0x68) & 1)) __asm__ volatile("wfi");
            alarm_disarm();                               // our own alarm needs no handler
        }
        if (!(m & 8)) R(USB_INT_CLR) = USB_RECV_PKT;      // interrupts off globally: nothing else clears it
    }
    __asm__ volatile("csrw mstatus, %0" :: "r"(m));      // pending pin / USB handlers run here
    idle_seen = irq_count;
}
void yield() {}

// ── pins ────────────────────────────────────────────────────────────────────
namespace GPIO {

static bool pin_ok(uint8_t p) { return p <= 21 && !(p >= 11 && p <= 19); }

void release_pwm(uint8_t pin);   // analog.cpp

void pinMode(uint8_t p, uint8_t mode) {
    if (!pin_ok(p)) return;
    release_pwm(p);                                     // a pin taken over from analogWrite
    uint32_t io = (1u << 12) | (2u << 10);              // MCU_SEL = GPIO, drive strength 2
    if (mode & 0x01) io |= 1u << 9;                     // FUN_IE: input enabled
    if (mode == INPUT_PULLUP) io |= 1u << 8;            // FUN_WPU
    if (mode == INPUT_PULLDOWN) io |= 1u << 7;          // FUN_WPD
    R(IOMUX + 4 + 4 * p) = io;
    if (mode == OUTPUT) {
        R(GPIO_BASE + 0x554 + 4 * p) = 128;             // FUNCn_OUT_SEL: driven by GPIO_OUT
        R(GPIO_BASE + 0x24) = 1u << p;                  // ENABLE_W1TS
    } else {
        R(GPIO_BASE + 0x28) = 1u << p;                  // ENABLE_W1TC
    }
}
void digitalWrite(uint8_t p, uint8_t v) { if (pin_ok(p)) R(GPIO_BASE + (v ? 0x08 : 0x0C)) = 1u << p; }
int  digitalRead(uint8_t p) { return pin_ok(p) ? (int)((R(GPIO_BASE + 0x3C) >> p) & 1) : LOW; }

unsigned long pulseIn(uint8_t p, uint8_t state, unsigned long timeout) {
    const unsigned long t0 = micros();
    while (digitalRead(p) == state) if (micros() - t0 >= timeout) return 0;   // a pulse already running
    while (digitalRead(p) != state) if (micros() - t0 >= timeout) return 0;
    const unsigned long start = micros();
    while (digitalRead(p) == state) if (micros() - t0 >= timeout) return 0;
    return micros() - start;
}
void shiftOut(uint8_t d, uint8_t c, uint8_t order, uint8_t val) {
    for (int i = 0; i < 8; ++i) {
        digitalWrite(d, order == LSBFIRST ? (val >> i) & 1 : (val >> (7 - i)) & 1);
        digitalWrite(c, HIGH); digitalWrite(c, LOW);
    }
}
uint8_t shiftIn(uint8_t d, uint8_t c, uint8_t order) {
    uint8_t v = 0;
    for (int i = 0; i < 8; ++i) {
        digitalWrite(c, HIGH);
        if (digitalRead(d)) v |= order == LSBFIRST ? 1u << i : 1u << (7 - i);
        digitalWrite(c, LOW);
    }
    return v;
}

// ── pin interrupts ──
namespace {
struct Handler { void (*fn)(void *); void * arg; };
Handler handlers[22];
void call_plain(void * f) { ((void (*)())f)(); }
}

void dispatch_interrupts() {                            // in interrupt context (__irq_entry, line 2)
    const uint32_t st = R(GPIO_BASE + 0x5C);            // GPIO_PCPU_INT: pending, enabled pins
    R(GPIO_BASE + 0x4C) = st;                           // GPIO_STATUS_W1TC
    for (uint32_t m = st; m; m &= m - 1) {
        const int p = __builtin_ctz(m);
        if (p < 22 && handlers[p].fn) handlers[p].fn(handlers[p].arg);
    }
}

void attachInterruptArg(uint8_t p, void (*fn)(void *), void * arg, uint8_t mode) {
    if (!pin_ok(p) || !fn || mode < RISING || mode > ONHIGH) return;
    static bool routed = false;
    if (!routed) {                                      // GPIO source -> CPU line 2, priority 1, level
        R(INTMTX + 4 * SRC_GPIO) = CPU_INT_GPIO;
        R(INTMTX + 0x108) &= ~(1u << CPU_INT_GPIO);
        R(INTMTX + 0x114 + 4 * CPU_INT_GPIO) = 1;
        R(INTMTX + 0x104) |= 1u << CPU_INT_GPIO;
        routed = true;
    }
    R(IOMUX + 4 + 4 * p) |= 1u << 9;                    // FUN_IE: the pin must be readable
    const uint32_t pinreg = GPIO_BASE + 0x74 + 4 * p;   // GPIO_PINn
    R(pinreg) &= ~((0x1Fu << 13) | (7u << 7));          // INT_ENA off while changing
    handlers[p] = {fn, arg};
    R(GPIO_BASE + 0x4C) = 1u << p;                      // drop a stale edge
    R(pinreg) |= ((uint32_t)mode << 7) | (1u << 13);    // INT_TYPE, INT_ENA: this CPU
    interrupts();                                       // from now on mstatus.MIE stays on
}
void attachInterrupt(uint8_t p, void (*fn)(), uint8_t mode) { attachInterruptArg(p, call_plain, (void *)fn, mode); }
void detachInterrupt(uint8_t p) {
    if (!pin_ok(p)) return;
    R(GPIO_BASE + 0x74 + 4 * p) &= ~((0x1Fu << 13) | (7u << 7));
    R(GPIO_BASE + 0x4C) = 1u << p;
    handlers[p] = {nullptr, nullptr};
}

}   // namespace GPIO

// ── random (xorshift32; seeded from the hardware RNG) ───────────────────────
static uint32_t rng_state = 0;
static uint32_t next_rand() {
    if (!rng_state) rng_state = R(RNG_DATA) | 1;
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5;
    return rng_state;
}
void randomSeed(unsigned long s) { if (s) rng_state = s; }
long random(long max) { return max <= 0 ? 0 : (long)(next_rand() % (uint32_t)max); }
long random(long lo, long hi) { return hi <= lo ? lo : lo + random(hi - lo); }

// ── Serial over USB Serial/JTAG ─────────────────────────────────────────────
UsbSerial Serial;

size_t UsbSerial::put(uint8_t c) {
    for (uint32_t i = 0; i < 40000; ++i)                // drop the byte rather than hang when no host reads
        if (R(USB_CONF) & 2u) { R(USB_EP1) = c; return 1; }   // SERIAL_IN_EP_DATA_FREE
    return 0;
}
void UsbSerial::flush() { R(USB_CONF) = 1u; }           // WR_DONE: send the packet now
size_t UsbSerial::write(uint8_t c) { size_t n = put(c); flush(); return n; }
size_t UsbSerial::write(const uint8_t * b, size_t len) { size_t n = 0; while (len--) n += put(*b++); flush(); return n; }
size_t UsbSerial::write(const char * s) { return write((const uint8_t *)s, strlen(s)); }
int UsbSerial::available() { return peeked_ >= 0 || (R(USB_CONF) & 4u) ? 1 : 0; }   // SERIAL_OUT_EP_DATA_AVAIL
int UsbSerial::read() {
    if (peeked_ >= 0) { int c = peeked_; peeked_ = -1; return c; }
    return (R(USB_CONF) & 4u) ? (int)(R(USB_EP1) & 0xFF) : -1;
}
int UsbSerial::peek() { if (peeked_ < 0) peeked_ = read(); return peeked_; }

size_t UsbSerial::put_u64(unsigned long long v, int base) {
    if (base < 2 || base > 16) base = 10;
    char b[65]; int n = 0;
    do { b[n++] = "0123456789ABCDEF"[v % base]; v /= base; } while (v);
    size_t w = 0; while (n) w += put(b[--n]);
    return w;
}
size_t UsbSerial::print(unsigned long long v, int base) { size_t n = put_u64(v, base); flush(); return n; }
size_t UsbSerial::print(long long v, int base) {
    size_t n = 0;
    if (v < 0 && base == DEC) { n += put('-'); v = -v; }
    n += put_u64((unsigned long long)v, base); flush(); return n;
}
size_t UsbSerial::print(unsigned long v, int base) { return print((unsigned long long)v, base); }
size_t UsbSerial::print(long v, int base) { return print((long long)v, base); }
size_t UsbSerial::print(double v, int digits) {
    size_t n = 0;
    if (v != v) { return write("nan"); }
    if (v < 0) { n += put('-'); v = -v; }
    double r = 0.5; for (int i = 0; i < digits; ++i) r /= 10; v += r;   // round, as Arduino does
    if (v > 4294967040.0) { flush(); return n + write("ovf"); }
    const unsigned long ip = (unsigned long)v; double frac = v - ip;
    n += put_u64(ip, 10);
    if (digits > 0) n += put('.');
    while (digits-- > 0) { frac *= 10; const int d = (int)frac; n += put('0' + d); frac -= d; }
    flush(); return n;
}
