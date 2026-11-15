// Bare-metal ESP32-C3 test firmware: line protocol over the built-in USB Serial/JTAG.
//   device -> host: "HB <seconds>" once a second, replies below
//   host -> device: PING -> PONG | VER -> VER ... | LED <pin> <0|1> -> OK | GET <pin> -> IN <pin> <0|1>
// No pin is driven until a LED command asks for it.
#include <stdint.h>
#define R(a) (*(volatile uint32_t *)(a))
#define USB_EP1 0x60043000
#define USB_CONF 0x60043004
#define WR_DONE 1u
#define IN_FREE 2u
#define OUT_AVAIL 4u
#define WDT_KEY 0x50D83AA1u
#define SYST 0x60023000
#define GPIO 0x60004000
#define IOMUX 0x60009000

__attribute__((naked, section(".text.start"))) void _start(void) {
  __asm__("la sp, _stack_top\n j main\n");
}
extern uint32_t _bss, _ebss;

static void wdt_off(void) {
  R(0x6001F064) = WDT_KEY; R(0x6001F048) = 1u << 22; R(0x6001F064) = 0;   // TIMG0
  R(0x60020064) = WDT_KEY; R(0x60020048) = 1u << 22; R(0x60020064) = 0;   // TIMG1
  R(0x600080A8) = WDT_KEY; R(0x60008090) = 0; R(0x600080A8) = 0;          // RTC WDT
  R(0x600080B0) = 0x8F1D312Au; R(0x600080AC) |= 1u << 31; R(0x600080B0) = 0;  // super WDT auto-feed
}
static uint32_t now_lo(void) {       // systimer unit 0, 16 MHz, low word (wraps after 268 s; used as a delta)
  R(SYST + 0x04) = 1u << 30;
  while (!(R(SYST + 0x04) & (1u << 29))) {}
  return R(SYST + 0x44);
}
static void putc_(char c) {
  for (uint32_t i = 0; i < 40000; i++)     // never block forever when no host is reading
    if (R(USB_CONF) & IN_FREE) { R(USB_EP1) = (uint8_t)c; return; }
}
static void flush_(void) { R(USB_CONF) = WR_DONE; }
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void putu(uint32_t v) {
  char b[11]; int n = 0;
  do { b[n++] = '0' + v % 10; v /= 10; } while (v);
  while (n) putc_(b[--n]);
}
static int pin_ok(int p) {           // not USB (18,19), not flash (11-17), not the BOOT strap (9), not 2 (strap)
  return p == 0 || p == 1 || p == 3 || p == 4 || p == 5 || p == 6 || p == 7 || p == 8 || p == 10 || p == 20 || p == 21;
}
static int parse(const char **s) {
  while (**s == ' ') (*s)++;
  if (**s < '0' || **s > '9') return -1;
  int v = 0;
  while (**s >= '0' && **s <= '9' && v < 100) v = v * 10 + (*(*s)++ - '0');
  return v;
}
static int eq(const char *a, const char *b, int n) { for (int i = 0; i < n; i++) if (a[i] != b[i]) return 0; return 1; }
static void handle(const char *l) {
  if (eq(l, "PING", 5)) puts_("PONG\n");
  else if (eq(l, "VER", 4)) puts_("VER baremetal-test 1\n");
  else if (eq(l, "LED ", 4) || eq(l, "GET ", 4)) {
    const char *s = l + 4; int get = l[0] == 'G';
    int p = parse(&s), v = get ? 0 : parse(&s);
    if (!pin_ok(p) || v < 0 || v > 1) { puts_("ERR pin\n"); return; }
    R(IOMUX + 4 + 4 * p) = (1u << 12) | (1u << 9) | (2u << 10);  // GPIO function, input enabled
    if (get) { puts_("IN "); putu(p); putc_(' '); putu((R(GPIO + 0x3C) >> p) & 1); putc_('\n'); return; }
    R(GPIO + 0x554 + 4 * p) = 128;                               // plain GPIO output
    R(GPIO + (v ? 0x08 : 0x0C)) = 1u << p;
    R(GPIO + 0x24) = 1u << p;
    puts_("OK\n");
  } else puts_("ERR cmd\n");
}
void main(void) {
  for (uint32_t *p = &_bss; p < &_ebss; p++) *p = 0;
  wdt_off();
  static char line[32]; int n = 0;
  uint32_t last = now_lo(), secs = 0;
  puts_("BOOT\n"); flush_();
  for (;;) {
    while (R(USB_CONF) & OUT_AVAIL) {
      char c = (char)R(USB_EP1);
      if (c == '\r') continue;
      if (c == '\n') { line[n] = 0; handle(line); flush_(); n = 0; }
      else if (n < (int)sizeof line - 1) line[n++] = c;
    }
    if (now_lo() - last >= 16000000u) {
      last += 16000000u; secs++;
      puts_("HB "); putu(secs); putc_('\n'); flush_();
    }
  }
}
