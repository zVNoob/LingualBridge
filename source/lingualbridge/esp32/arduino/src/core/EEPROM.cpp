// EEPROM.cpp -- see EEPROM.h. Flash access through the ESP32-C3 mask ROM (addresses from ESP-IDF
// components/esp_rom/esp32c3/ld/esp32c3.rom.ld). The program runs from SRAM, so the flash cache
// does not have to be disabled around erase/write as it would under ESP-IDF.
#include "EEPROM.h"

namespace {
// all return 0 on success (ESP_ROM_SPIFLASH_RESULT_OK)
using erase_fn  = int (*)(uint32_t sector);
using write_fn  = int (*)(uint32_t dest, const uint32_t * src, int32_t len);
using read_fn   = int (*)(uint32_t src, uint32_t * dest, int32_t len);
using unlock_fn = int (*)();
using config_fn = int (*)(uint32_t id, uint32_t chip_size, uint32_t block, uint32_t sector, uint32_t page, uint32_t status_mask);
const auto rom_erase_sector = (erase_fn)0x40000128;
const auto rom_write        = (write_fn)0x4000012c;
const auto rom_read         = (read_fn)0x40000130;
const auto rom_config_param = (config_fn)0x40000134;
const auto rom_unlock       = (unlock_fn)0x40000140;
struct RomFlashChip { uint32_t device_id, chip_size, block_size, sector_size, page_size, status_mask; };
RomFlashChip ** const rom_legacy_data = (RomFlashChip **)0x3fcdfff0;   // first member: the chip parameters

bool ready = false;
bool flash_init() {
    if (ready) return true;
    // the ROM bounds-checks against its idea of the chip size; make sure it is the real 4 MB
    RomFlashChip * c = *rom_legacy_data;
    if ((uintptr_t)c < 0x3FC80000u || (uintptr_t)c >= 0x3FCE0000u) c = nullptr;   // not where ROM data lives: leave it
    if (c && c->chip_size != FLASH_SIZE) rom_config_param(c->device_id, FLASH_SIZE, 0x10000, FLASH_SECTOR, 256, 0xFFFF);
    ready = rom_unlock() == 0;    // clear the chip's write-protect bits
    return ready;
}
extern "C" uint8_t _flash_free_start[], _flash_free_end[];   // link.ld; addresses are the values
bool ok_range(uint32_t addr, uint32_t len) { return addr % 4 == 0 && len % 4 == 0 && addr <= FLASH_SIZE && len <= FLASH_SIZE - addr; }

uint32_t crc32(const uint8_t * p, size_t n, uint32_t c = 0xFFFFFFFFu) {
    while (n--) { c ^= *p++; for (int k = 0; k < 8; ++k) c = (c >> 1) ^ (0xEDB88320u & -(c & 1)); }
    return c;
}
constexpr uint32_t MAGIC = 0x45455031u;   // "EEP1"
struct Header { uint32_t magic, seq, size, crc; };   // crc over seq, size and the data
constexpr size_t MAX_DATA = FLASH_SECTOR - sizeof(Header);
}   // namespace

uint32_t flashFreeStart() { return (uint32_t)(uintptr_t)_flash_free_start; }
uint32_t flashFreeEnd()   { return (uint32_t)(uintptr_t)_flash_free_end; }

bool flashErase(uint32_t sector) {
    return sector >= flashFreeStart() / FLASH_SECTOR && sector < flashFreeEnd() / FLASH_SECTOR &&
           flash_init() && rom_erase_sector(sector) == 0;
}
bool flashWrite(uint32_t addr, const void * src, uint32_t len) {   // src copied through an aligned RAM buffer
    if (!ok_range(addr, len) || addr < flashFreeStart() || addr + len > flashFreeEnd() || !flash_init()) return false;
    uint32_t buf[64];
    for (uint32_t o = 0; o < len; o += sizeof buf) {
        const uint32_t n = min(len - o, (uint32_t)sizeof buf);
        memcpy(buf, (const uint8_t *)src + o, n);
        if (rom_write(addr + o, buf, (int32_t)n) != 0) return false;
    }
    return true;
}
bool flashRead(uint32_t addr, void * dst, uint32_t len) {
    if (!ok_range(addr, len) || !flash_init()) return false;
    uint32_t buf[64];
    for (uint32_t o = 0; o < len; o += sizeof buf) {
        const uint32_t n = min(len - o, (uint32_t)sizeof buf);
        if (rom_read(addr + o, buf, (int32_t)n) != 0) return false;
        memcpy((uint8_t *)dst + o, buf, n);
    }
    return true;
}

EEPROMClass EEPROM;

bool EEPROMClass::begin(size_t size, uint32_t offset) {
    if (size == 0 || size > MAX_DATA || offset % FLASH_SECTOR) return false;
    const uint32_t free_len = flashFreeEnd() - flashFreeStart();
    if (offset > free_len || EEPROM_SECTORS * FLASH_SECTOR > free_len - offset) return false;
    end();
    base_ = flashFreeStart() + offset;
    const size_t alloc = (size + 3) & ~(size_t)3;   // flash writes go in 4-byte words
    data_ = (uint8_t *)malloc(alloc);
    if (!data_) return false;
    memset(data_, 0xFF, alloc);           // like a fresh EEPROM
    size_ = size; dirty_ = false; seq_ = 0; slot_ = EEPROM_SECTORS - 1;
    // newest valid copy: highest sequence number whose CRC checks out
    uint8_t * tmp = (uint8_t *)malloc(MAX_DATA);
    for (uint32_t s = 0; tmp && s < EEPROM_SECTORS; ++s) {
        Header h;
        if (!flashRead((base_ + s * FLASH_SECTOR), &h, sizeof h) || h.magic != MAGIC || h.size > MAX_DATA || h.seq <= seq_) continue;
        const uint32_t n = (h.size + 3) & ~3u;
        if (!flashRead((base_ + s * FLASH_SECTOR) + sizeof h, tmp, n)) continue;
        if (~crc32(tmp, h.size, crc32((const uint8_t *)&h.seq, 8)) != h.crc) continue;
        memcpy(data_, tmp, min((size_t)h.size, size));   // a smaller/larger earlier size: keep the overlap
        seq_ = h.seq; slot_ = s;
    }
    free(tmp);
    return true;
}

bool EEPROMClass::commit() {
    if (!data_) return false;
    if (!dirty_) return true;
    Header h{MAGIC, seq_ + 1, (uint32_t)size_, 0};
    h.crc = ~crc32(data_, size_, crc32((const uint8_t *)&h.seq, 8));
    const uint32_t s = (slot_ + 1) % EEPROM_SECTORS, a = base_ + s * FLASH_SECTOR;
    // data first, header last: until the header is complete this sector is not a valid copy
    if (!flashErase(a / FLASH_SECTOR) || !flashWrite(a + sizeof h, data_, (size_ + 3) & ~(size_t)3) || !flashWrite(a, &h, sizeof h))
        return false;
    seq_ = h.seq; slot_ = s; dirty_ = false;
    return true;
}

void EEPROMClass::end() {
    if (!data_) return;
    commit();
    free(data_); data_ = nullptr; size_ = 0; base_ = 0;
}
