NAME := main

SRC_DIR := ./src
BUILD_DIR := .build

# bare-metal ESP32-C3 (RISC-V rv32imc), see src/core/Arduino.h
CXX := riscv64-unknown-elf-g++
ARCH := -march=rv32imc_zicsr -mabi=ilp32
# picolibc + libstdc++ (apt: picolibc-riscv64-unknown-elf, libstdc++-riscv64-unknown-elf-picolibc);
# the specs file adds their include and library paths. Our own startup code and link.ld replace
# picolibc's crt0 and linker script (-nostartfiles, -T).
SPECS := --specs=picolibcpp.specs
CXXFLAGS := -std=c++20 -MMD $(ARCH) $(SPECS) -Wall -Wextra \
            -fno-exceptions -fno-rtti -fno-threadsafe-statics -fno-use-cxa-atexit \
            -ffunction-sections -fdata-sections
LDFLAGS := -nostartfiles -T link.ld -Wl,--gc-sections -Wl,--no-warn-rwx-segments -Wl,-Map,$(NAME).map

LIBS := stdc++ supc++ m c gcc
LDLIBS := $(addprefix -l, $(LIBS))

ESPTOOL := $(abspath ../.venv/bin/esptool)
CHIP := esp32c3
PORT ?= /dev/ttyACM0



SRC_DIRS := $(shell find $(SRC_DIR) -type d -not -path '*/.*')

SRCS := $(foreach inc, $(SRC_DIRS), $(wildcard $(inc)/*.cpp))

INC_DIRS := $(foreach inc, $(SRC_DIRS), -I$(inc))

OBJS := $(SRCS:$(SRC_DIR)/%.cpp=$(BUILD_DIR)/%.o)
DEPS := $(OBJS:.o=.d)

BUILD_DIRS := $(BUILD_DIR)/ $(SRC_DIRS:$(SRC_DIR)/%=$(BUILD_DIR)/%/)

all: debug

debug: CXXFLAGS += -g -Og
debug: exec
release: CXXFLAGS += -Os -flto=auto
release: exec

exec: $(NAME).bin

$(NAME).elf: $(OBJS) link.ld
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(OBJS) $(LDLIBS) -o $@

# the ROM loader's image format, run from SRAM (no second-stage bootloader)
$(NAME).bin: $(NAME).elf
	$(ESPTOOL) --chip $(CHIP) elf2image --flash-mode dio --flash-size 4MB -o $@ $<

flash: exec
	$(ESPTOOL) --chip $(CHIP) -p $(PORT) write-flash --flash-mode keep --flash-size keep 0x0 $(NAME).bin

monitor:
	$(abspath ../.venv/bin/pyserial-miniterm) $(PORT) 115200

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIRS)
	$(CXX) $(CXXFLAGS) $(INC_DIRS) -c -o $@ $<

%/:
	mkdir -p $(@D)

clean:
	rm -rf $(BUILD_DIR)

fclean: clean
	rm -f $(NAME).elf $(NAME).bin $(NAME).map

-include $(DEPS)


.PHONY: all debug release exec flash monitor clean fclean
