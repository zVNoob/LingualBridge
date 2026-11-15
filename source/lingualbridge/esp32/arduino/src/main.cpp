// main.cpp -- mode switch for the LingualBridge translator on the phone (USB serial, one byte each way).
// (The previous polling version is in ../main.cpp.bak.)
//
//   buttons (GPIO 3, 4, 5 to GND)       LEDs (GPIO 6, 7, 10)
//   click one button   -> mode 1/2/3    solid N           mode N is live on the phone
//   hold all three 1 s -> mode 0 (rest) off               resting (nothing loaded)
//   hold 1 / 3 alone   -> volume down / up, while a mode is live: the first step after 1.5 s, then
//                         repeating faster the longer it is held (like a phone's volume keys); release
//                         stops at once and is not a click. Otherwise a long hold does nothing.
//                                       N blinks          waiting for the phone to load mode N
//                                       live LED flickers waiting for the phone to unload (mode 0)
//                                       all slow (1 s)    H: phone too hot / holding the start back
//                                       one by one        E: phone failed; the next click retries
//                                       (1, off, 2, off, 3, off: 150 ms each)
//                                       all fast (200 ms) no answer from the phone (watchdog)
//
//   ESP -> phone: '1'-'3' / '0' a request (resent with every watchdog while waiting), 'W' watchdog,
//                 '+' / '-' one volume step (the phone pings at the new level)
//   phone -> ESP: digit = that mode is live, 'W' = alive (followed by its state), 'H', 'E'
//
// Event-driven for battery: the core sleeps in idle() until a button edge, a byte from the phone
// or the next deadline (debounce, hold, blink step, watchdog). 20 MHz is plenty. LED brightness
// is PWM (LED_LEVEL). Current draw is not measured yet. The button handler only counts edges: no
// timer reads in interrupt context.
#include "Arduino.h"
#include <atomic>
using namespace GPIO;

// ── configuration ──
constexpr uint8_t  BUTTON[3]      = {3, 4, 5};
constexpr uint8_t  LED[3]         = {6, 7, 10};
constexpr uint32_t LED_LEVEL      = 255;       // brightness 0..255. 255 = steady on, no PWM flicker; set the
                                               // real brightness with the resistor. If dimming: >= 128 and
                                               // GPIO::analogWriteFrequency(10000) against visible flicker
constexpr uint32_t CPU_MHZ        = 20;
constexpr uint32_t DEBOUNCE_MS    = 50;        // a button state counts once stable this long
constexpr uint32_t HOLD_REST_MS   = 1000;      // all three held: rest
constexpr uint32_t HOLD_VOL_MS    = 1500;      // button 1 / 3 held alone: volume control starts
constexpr uint32_t VOL_SLOW_MS    = 300;       // repeat interval for the first VOL_SLOW_STEPS repeats,
constexpr uint32_t VOL_FAST_MS    = 150;       // then this
constexpr int      VOL_SLOW_STEPS = 3;
constexpr uint32_t WD_IDLE_MS     = 120000;    // watchdog when settled (60-120 s)
constexpr uint32_t WD_WAIT_MS     = 5000;      // ... while waiting for the phone (5-10 s)
constexpr uint32_t WD_REPLY_MS    = 5000;      // no 'W' back within this: phone unresponsive
constexpr uint32_t BLINK_WAIT_MS  = 350, FLICKER_MS = 120, BLINK_HOT_MS = 1000, CHASE_MS = 150, BLINK_LOST_MS = 200;

constexpr int NONE = -1;

// ── state ──
static std::atomic<uint32_t> edges{0};         // button edges, counted by the interrupt handler
static void on_edge() { edges.fetch_add(1, std::memory_order_relaxed); }

static int  want = NONE;                       // requested mode, NONE when nothing is pending
static int  host = NONE;                       // mode the phone last reported (NONE: not heard yet)
static char status = 0;                        // 'H', 'E' or 0
static bool no_phone = false;                  // a watchdog went unanswered

static unsigned long now_ms;
static bool waiting() { return want != NONE && want != host; }

static void send(char c) { Serial.write((uint8_t)c); }

// ── watchdog ──
static unsigned long next_w = 0;               // when to send the next 'W'
static bool w_pending = false;                 // sent, no answer yet
static unsigned long w_sent = 0;
static void schedule_w(unsigned long in_ms) { next_w = now_ms + in_ms; }
static void send_w() {
    send('W');
    if (waiting()) send((char)('0' + want));   // resend the request: the phone may have missed it
    if (!w_pending) { w_pending = true; w_sent = now_ms; }
    schedule_w(waiting() || no_phone ? WD_WAIT_MS : WD_IDLE_MS);
}

static void request(int mode) {
    if (status == 'E') status = 0;             // a click retries after a failure
    if (mode == host) { want = NONE; return; } // already there
    want = mode;
    send((char)('0' + mode));
    schedule_w(WD_WAIT_MS);                    // faster watchdog + resend while waiting
}

// ── bytes from the phone ──
static void from_phone(int c) {
    no_phone = false;                          // anything at all means it is alive
    if (c == 'W') { w_pending = false; return; }
    if (c >= '0' && c <= '3') {
        host = c - '0';
        status = 0;
        if (want == host) want = NONE;         // done; otherwise keep asking (e.g. its boot-time '0')
        if (!waiting()) schedule_w(WD_IDLE_MS);
        return;
    }
    if (c == 'H') status = 'H';
    if (c == 'E') { status = 'E'; host = 0; want = NONE; }   // it gave up and rests
}

// ── buttons: debounced state, click / hold gestures ──
static uint32_t seen_edges = 0;
static unsigned long last_edge = 0;
static bool settling = false;
static uint8_t stable = 0;                     // bit i: button i held (debounced)
static uint8_t gesture = 0;                    // buttons pressed since all were last up
static bool hold_running = false, hold_done = false;
static unsigned long hold_start = 0;

// volume: button 1 (down) or 3 (up) held alone
static int vol_button = NONE;                  // 0 or 2 while it is the only button held since all were up
static unsigned long vol_start = 0, vol_next = 0;
static bool vol_on = false;                    // stepping
static int vol_steps = 0;
static bool long_hold = false;                 // held past HOLD_VOL_MS: the release is not a click
static bool can_volume() { return host > 0 && !waiting() && status == 0 && !no_phone; }
static void vol_step() {
    if (!can_volume()) { vol_on = false; return; }   // the phone stopped serving a mode: stop quietly
    send(vol_button == 0 ? '-' : '+');
    ++vol_steps;
    vol_next = now_ms + (vol_steps <= VOL_SLOW_STEPS ? VOL_SLOW_MS : VOL_FAST_MS);
}

static uint8_t read_buttons() {
    uint8_t m = 0;
    for (int i = 0; i < 3; ++i) if (!digitalRead(BUTTON[i])) m |= 1u << i;   // pressed = low
    return m;
}
static void update_buttons() {
    const uint32_t e = edges.load(std::memory_order_relaxed);
    if (e != seen_edges) { seen_edges = e; last_edge = now_ms; settling = true; }
    if (settling && now_ms - last_edge >= DEBOUNCE_MS) {
        settling = false;
        stable = read_buttons();
        gesture |= stable;
        if (stable == 0b111 && !hold_running && !hold_done) { hold_running = true; hold_start = now_ms; }
        if (stable != 0b111) hold_running = false;
        if ((stable == 0b001 || stable == 0b100) && gesture == stable) {   // 1 or 3 alone, nothing else so far
            if (vol_button == NONE) { vol_button = stable == 0b001 ? 0 : 2; vol_start = now_ms; }
        } else { vol_button = NONE; vol_on = false; }
        if (stable == 0) {                     // gesture over: a single-button click picks a mode
            if (!hold_done && !long_hold && (gesture == 0b001 || gesture == 0b010 || gesture == 0b100))
                request(gesture == 0b001 ? 1 : gesture == 0b010 ? 2 : 3);
            gesture = 0; hold_done = false; long_hold = false;   // two buttons, or an unfinished hold: ignored
        }
    }
    if (vol_button != NONE && !vol_on && !long_hold && now_ms - vol_start >= HOLD_VOL_MS) {
        long_hold = true;                      // from now on the release is not a click
        if (can_volume()) { vol_on = true; vol_steps = 0; vol_step(); }
    }
    if (vol_on && (long)(now_ms - vol_next) >= 0) vol_step();
    if (hold_running && now_ms - hold_start >= HOLD_REST_MS) {
        hold_running = false; hold_done = true;   // fires while still held: visible right away
        request(0);
    }
}

// ── LEDs ──
static uint8_t shown = 0xFF;
static void show(uint8_t mask) {
    if (mask == shown) return;
    for (int i = 0; i < 3; ++i) analogWrite(LED[i], (mask >> i) & 1 ? LED_LEVEL : 0);
    shown = mask;
}
// on/off phase of a blink with this half-period; *next = ms until it flips
static bool phase(unsigned long half, unsigned long * next) {
    *next = half - now_ms % half;
    return (now_ms / half) % 2 == 0;
}
static unsigned long update_leds() {           // returns ms until the pattern changes
    unsigned long next = 60000;
    uint8_t mask;
    if (no_phone)                   mask = phase(BLINK_LOST_MS, &next) ? 0b111 : 0;
    else if (status == 'E') {       // LED by LED with a dark gap: 1, off, 2, off, 3, off (CHASE_MS each)
        const unsigned long slot = (now_ms / CHASE_MS) % 6;
        next = CHASE_MS - now_ms % CHASE_MS;
        mask = slot % 2 == 0 ? 1u << (slot / 2) : 0;
    }
    else if (status == 'H')         mask = phase(BLINK_HOT_MS, &next) ? 0b111 : 0;
    else if (waiting() && want > 0) mask = phase(BLINK_WAIT_MS, &next) ? 1u << (want - 1) : 0;
    else if (waiting())             mask = host > 0 && phase(FLICKER_MS, &next) ? 1u << (host - 1) : 0;
    else                            mask = host > 0 ? 1u << (host - 1) : 0;
    show(mask);
    return next;
}

int main() {
    setCpuFrequencyMhz(CPU_MHZ);
    for (uint8_t b : BUTTON) { pinMode(b, INPUT_PULLUP); attachInterrupt(b, on_edge, CHANGE); }
    for (uint8_t l : LED) analogWrite(l, 0);
    now_ms = millis();
    stable = read_buttons(); gesture = stable; hold_done = stable != 0;   // held at reset: not a click
    send_w();                                  // learn the phone's state (it answers 'W' + state)

    for (;;) {
        now_ms = millis();
        while (Serial.available()) from_phone(Serial.read());
        update_buttons();
        if (w_pending && now_ms - w_sent >= WD_REPLY_MS) {   // unanswered: phone gone (or not up yet)
            w_pending = false; no_phone = true;
            schedule_w(WD_WAIT_MS);
        }
        if ((long)(now_ms - next_w) >= 0) send_w();

        // sleep until the nearest deadline, or an interrupt (button edge, byte from the phone)
        unsigned long sleep_ms = update_leds();
        auto sooner = [&](long left) { if (left < 0) left = 0; if ((unsigned long)left < sleep_ms) sleep_ms = left; };
        sooner((long)(next_w - now_ms));
        if (w_pending)    sooner((long)(w_sent + WD_REPLY_MS - now_ms));
        if (settling)     sooner((long)(last_edge + DEBOUNCE_MS - now_ms));
        if (hold_running) sooner((long)(hold_start + HOLD_REST_MS - now_ms));
        if (vol_button != NONE && !vol_on && !long_hold) sooner((long)(vol_start + HOLD_VOL_MS - now_ms));
        if (vol_on)       sooner((long)(vol_next - now_ms));
        if (sleep_ms) idle(sleep_ms);
    }
}
