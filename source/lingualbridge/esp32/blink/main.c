// Bare-metal ESP32-C3 port of the Arduino sketch:
//   setup(): pinMode(0, OUTPUT); pinMode(1, OUTPUT);
//   loop():  0 HIGH, 1 LOW; delay(1000); 0 LOW, 1 HIGH; delay(1000);   (alternating)
// Same layout as ../fw (ROM loader -> SRAM, no bootloader, link.ld); registers per the ESP32-C3 TRM.
#include <stdint.h>
#define R(a) (*(volatile uint32_t *)(a))
#define WDT_KEY 0x50D83AA1u
#define SYST  0x60023000
#define GPIO  0x60004000
#define IOMUX 0x60009000

__attribute__((naked, section(".text.start"))) void _start(void) {
  __asm__("la sp, _stack_top\n j main\n");
}
extern uint32_t _bss, _ebss;

static void wdt_off(void) {          // Arduino's core feeds these; bare metal has to turn them off
  R(0x6001F064) = WDT_KEY; R(0x6001F048) = 1u << 22; R(0x6001F064) = 0;   // TIMG0
  R(0x60020064) = WDT_KEY; R(0x60020048) = 1u << 22; R(0x60020064) = 0;   // TIMG1
  R(0x600080A8) = WDT_KEY; R(0x60008090) = 0; R(0x600080A8) = 0;          // RTC WDT
  R(0x600080B0) = 0x8F1D312Au; R(0x600080AC) |= 1u << 31; R(0x600080B0) = 0;  // super WDT auto-feed
}
static uint32_t now_lo(void) {       // systimer unit 0, 16 MHz
  R(SYST + 0x04) = 1u << 30;
  while (!(R(SYST + 0x04) & (1u << 29))) {}
  return R(SYST + 0x44);
}
static void delay(uint32_t ms) {     // delta arithmetic survives the 32-bit wrap
  const uint32_t t0 = now_lo();
  while (now_lo() - t0 < ms * 16000u) {}
}
static void pin_mode_output(int p) {
  R(IOMUX + 4 + 4 * p) = (1u << 12) | (2u << 10);  // MCU_SEL = GPIO function, drive strength 2
  R(GPIO + 0x554 + 4 * p) = 128;                   // GPIO_FUNCn_OUT_SEL: plain GPIO output
  R(GPIO + 0x24) = 1u << p;                        // GPIO_ENABLE_W1TS
}
static void digital_write(int p, int v) { R(GPIO + (v ? 0x08 : 0x0C)) = 1u << p; }   // OUT_W1TS / OUT_W1TC

void main(void) {
  for (uint32_t *p = &_bss; p < &_ebss; p++) *p = 0;
  wdt_off();
  pin_mode_output(0);
  pin_mode_output(1);
  for (;;) {
    digital_write(0, 1); digital_write(1, 0); delay(1000);
    digital_write(0, 0); digital_write(1, 1); delay(1000);
  }
}
