// analog.cpp -- GPIO::analogWrite (LEDC PWM) and GPIO::analogRead (SAR ADC1, one-shot) for the
// bare-metal ESP32-C3. Register sequences follow ESP-IDF v5.3 (hal/esp32c3 ledc_ll.h, adc_ll.h,
// hal/adc_oneshot_hal.c, adc_hal_common.c).
#include "Arduino.h"

namespace {
inline volatile uint32_t & R(uint32_t addr) { return *(volatile uint32_t *)addr; }
constexpr uint32_t GPIO_BASE = 0x60004000, IOMUX = 0x60009000;
constexpr uint32_t PERIP_CLK_EN0 = 0x600C0010, PERIP_RST_EN0 = 0x600C0018;

// ── LEDC ──
constexpr uint32_t LEDC = 0x60019000;
constexpr uint32_t LEDC_TIMER0_CONF = LEDC + 0xA0, LEDC_CONF = LEDC + 0xD0;
constexpr uint32_t LEDC_SIG_OUT0 = 45;      // GPIO matrix output signal of channel 0 (gpio_sig_map.h)
constexpr int      CHANNELS = 6;
constexpr uint32_t LEDC_HZ = 40000000;      // crystal clock (LEDC_CONF.APB_CLK_SEL = 3)

bool     pwm_ready = false;
uint8_t  pwm_bits = 8;
uint32_t pwm_hz = 1000;
int8_t   chan_pin[CHANNELS] = {-1, -1, -1, -1, -1, -1};

uint32_t ch_reg(int ch, uint32_t off) { return LEDC + 0x14 * ch + off; }   // CONF0 0, HPOINT 4, DUTY 8, CONF1 C

// divider = 40 MHz / (hz * 2^bits), 10.8 fixed point, at least 1.0, below 2^10
uint32_t divider(uint32_t hz, uint8_t bits) {
    const uint64_t d = ((uint64_t)LEDC_HZ << 8) / ((uint64_t)hz << bits);
    return d >= 256 && d < (1u << 18) ? (uint32_t)d : 0;
}
void timer_apply() {
    const uint32_t conf = pwm_bits | (divider(pwm_hz, pwm_bits) << 4);      // DUTY_RES, CLK_DIV (tick_sel 0)
    R(LEDC_TIMER0_CONF) = conf | (1u << 23);                              // RST
    R(LEDC_TIMER0_CONF) = conf | (1u << 25);                              // PARA_UP: latch
}
void pwm_init() {
    R(PERIP_CLK_EN0) |= 1u << 11;                       // LEDC clock on
    R(PERIP_RST_EN0) &= ~(1u << 11);                    // out of reset
    R(LEDC_CONF) = (1u << 31) | 3;                      // CLK_EN, clock = crystal
    timer_apply();
    pwm_ready = true;
}
void set_duty(int ch, uint32_t value) {
    const uint32_t max = (1u << pwm_bits) - 1;
    const uint32_t duty = value >= max ? (1u << pwm_bits) : value;           // full scale: always on
    R(ch_reg(ch, 0x4)) = 0;                                                   // HPOINT
    R(ch_reg(ch, 0x8)) = duty << 4;                                           // DUTY (4 fraction bits)
    R(ch_reg(ch, 0xC)) = (1u << 31) | (1u << 30) | (1u << 20) | (1u << 10);  // DUTY_START, INC, NUM 1, CYCLE 1
    R(ch_reg(ch, 0x0)) = (1u << 2) | (1u << 4);                               // timer 0, SIG_OUT_EN, PARA_UP
}

// ── SAR ADC ──
constexpr uint32_t SARADC = 0x60040000;
constexpr uint32_t ADC_CTRL = SARADC + 0x00, ADC_ONETIME = SARADC + 0x20, ADC_DATA1 = SARADC + 0x2C;
constexpr uint32_t ADC_INT_RAW = SARADC + 0x44, ADC_INT_CLR = SARADC + 0x4C, ADC_CLKM = SARADC + 0x54;
constexpr uint32_t ADC1_DONE = 1u << 31;
constexpr uint32_t ATTEN_11DB = 3;

// analog configuration bus (regi2c), through the ROM: SAR ADC block 0x69
using i2c_write_fn = void (*)(uint8_t block, uint8_t host, uint8_t reg, uint8_t msb, uint8_t lsb, uint8_t data);
const auto rom_i2c_writeReg_Mask = (i2c_write_fn)0x40001960;
void sar_i2c(uint8_t reg, uint8_t msb, uint8_t lsb, uint8_t v) { rom_i2c_writeReg_Mask(0x69, 0, reg, msb, lsb, v); }

bool    adc_ready = false;
uint8_t read_bits = 12;

uint32_t convert(uint32_t channel) {                     // one-shot conversion on ADC1, 12-bit result
    R(ADC_ONETIME) = (1u << 31) | (channel << 25) | (ATTEN_11DB << 23);   // ADC1 one-time, channel, atten
    R(ADC_INT_CLR) = ADC1_DONE;
    delayMicroseconds(5);                                 // the start edge must be seen by the slow ADC clock
    R(ADC_ONETIME) |= 1u << 29;                           // ONETIME_START
    const unsigned long t0 = micros();
    while (!(R(ADC_INT_RAW) & ADC1_DONE)) if (micros() - t0 > 1000) break;
    const uint32_t v = R(ADC_DATA1) & 0xFFF;
    R(ADC_ONETIME) = 0xFu << 25;                          // no channel, one-time sampling off
    return v;
}
void set_init_code(uint32_t code) {                       // ADC1 initial (offset) code
    sar_i2c(0x1, 3, 0, (uint8_t)(code >> 8));
    sar_i2c(0x0, 7, 0, (uint8_t)code);
}
// adc_hal_self_calibration: with the input tied to internal ground, binary-search the initial code
// at which a conversion just reads 0; median-ish average of 10 runs.
void self_calibrate() {
    sar_i2c(0x7, 5, 5, 1);                                // SAR1 ENCAL_GND: input = internal ground
    uint32_t codes[10], sum = 0;
    for (auto & c : codes) {
        uint32_t lo = 0, hi = 4096, mid = (lo + hi) / 2;
        set_init_code(mid);
        uint32_t v = convert(0xF);
        while (hi - lo > 1) {
            if (v == 0) hi = mid; else lo = mid;
            mid = (lo + hi) / 2;
            set_init_code(mid);
            v = convert(0xF);
            if (hi - lo == 1) { ++mid; set_init_code(mid); v = convert(0xF); }
        }
        c = mid; sum += mid;
    }
    uint32_t mn = codes[0], mx = codes[0];
    for (auto c : codes) { mn = c < mn ? c : mn; mx = c > mx ? c : mx; }
    const uint32_t rest = sum - mn - mx;                  // drop the extremes, round as ESP-IDF does
    set_init_code(rest % 8 < 4 ? rest / 8 : rest / 8 + 1);
    sar_i2c(0x7, 5, 5, 0);                                // back to the pin
}
void adc_init() {
    R(PERIP_CLK_EN0) |= 1u << 28;                         // APB_SARADC clock
    R(PERIP_RST_EN0) |= 1u << 28;
    R(PERIP_RST_EN0) &= ~(1u << 28);
    R(0x6000E044) &= ~(1u << 18);                         // ANA_CONFIG: I2C_SAR not forced down
    R(0x6000E048) |= 1u << 16;                            // ANA_CONFIG2: I2C_SAR forced up
    R(0x60008034) |= 1u << 22;                            // RTC_CNTL_ANA_CONF: SAR_I2C_PU
    R(ADC_CLKM) = (2u << 21) | (1u << 20) | (1u << 8) | 15;   // APB clock / 16, CLK_EN
    R(ADC_CTRL) = (R(ADC_CTRL) & ~((0xFFu << 7) | (3u << 27))) | (1u << 7) | (1u << 6) | (3u << 27);
                                                          // SAR_CLK_DIV 1, SAR_CLK_GATED, XPD_SAR_FORCE: on
    sar_i2c(0x2, 6, 4, 1);                                // SAR1 DREF
    self_calibrate();
    adc_ready = true;
}
}   // namespace

namespace GPIO {

void release_pwm(uint8_t pin) {                           // pinMode(): stop the channel driving this pin
    for (int ch = 0; ch < CHANNELS; ++ch)
        if (chan_pin[ch] == (int8_t)pin) { R(ch_reg(ch, 0x0)) = 1u << 4; chan_pin[ch] = -1; }   // SIG_OUT_EN off
}

void analogWrite(uint8_t pin, uint32_t value) {
    if (pin > 21 || (pin >= 11 && pin <= 19)) return;
    if (!pwm_ready) pwm_init();
    int ch = -1;
    for (int c = 0; c < CHANNELS; ++c) if (chan_pin[c] == (int8_t)pin) ch = c;
    if (ch < 0) {
        for (int c = 0; c < CHANNELS && ch < 0; ++c) if (chan_pin[c] < 0) ch = c;
        if (ch < 0) return;                                 // all 6 channels in use
        chan_pin[ch] = (int8_t)pin;
        R(IOMUX + 4 + 4 * pin) = (1u << 12) | (2u << 10) | (1u << 9);   // GPIO function, drive 2, readable
        R(GPIO_BASE + 0x554 + 4 * pin) = LEDC_SIG_OUT0 + ch;           // FUNCn_OUT_SEL: LEDC channel
        R(GPIO_BASE + 0x24) = 1u << pin;                                // output enable
    }
    set_duty(ch, value);
}
bool analogWriteResolution(uint8_t bits) {
    if (bits < 1 || bits > 14 || !divider(pwm_hz, bits)) return false;
    pwm_bits = bits;
    if (pwm_ready) timer_apply();
    return true;
}
bool analogWriteFrequency(uint32_t hz) {
    if (hz == 0 || !divider(hz, pwm_bits)) return false;
    pwm_hz = hz;
    if (pwm_ready) timer_apply();
    return true;
}

int analogRead(uint8_t pin) {
    if (pin > 4) return -1;                                 // ADC1: GPIO 0-4 = channels 0-4
    if (!adc_ready) adc_init();
    R(IOMUX + 4 + 4 * pin) &= ~(1u << 9);                   // digital input off (pulls left as set)
    R(GPIO_BASE + 0x28) = 1u << pin;                        // output off
    const uint32_t v = convert(pin);
    return read_bits >= 12 ? (int)(v << (read_bits - 12)) : (int)(v >> (12 - read_bits));
}
void analogReadResolution(uint8_t bits) { if (bits >= 1 && bits <= 16) read_bits = bits; }

}   // namespace GPIO
