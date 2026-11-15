# esp32 — mode-switch box firmware (ESP32-C3)

Bare-metal firmware for the handheld's button box: 3 buttons, 3 LEDs, USB serial to the phone.
No ESP-IDF, no Arduino core: the ROM loader loads the image straight into SRAM.

| Folder | What |
|---|---|
| `arduino/` | the firmware (`src/main.cpp`) and a small Arduino-style core (`src/core/`): GPIO, pin interrupts, PWM, ADC, EEPROM on flash, 128 KB heap, picolibc + libstdc++, `idle()` sleep |
| `blink/`, `fw/` | the first bare-metal tests (C): LED blink, and a serial PING/LED test |

The phone side of the protocol is `harness/src/mono.cc` (`--esp`) and
`harness/scripts/root/translator_boot.sh` (`ESP_DEV`); see WORKLOG §22.

## Build and flash

```
sudo apt install gcc-riscv64-unknown-elf picolibc-riscv64-unknown-elf libstdc++-riscv64-unknown-elf-picolibc
python3 -m venv .venv && .venv/bin/pip install esptool==5.6.0 pyserial
cd arduino
make release flash            # PORT=/dev/ttyACM1 if it enumerates elsewhere
make monitor                  # serial console (Ctrl+] quits)
```

The serial port needs the `dialout` group (`sudo usermod -aG dialout $USER`, then log in again).
For clangd: `make clean && bear -- make`; `arduino/.clangd` adds the cross headers.

## Pins

Buttons GPIO 3, 4, 5 (to GND, internal pull-up); LEDs GPIO 6, 7, 10. Avoid 2, 8, 9 (boot straps),
18, 19 (USB), 11–17 (internal flash).
