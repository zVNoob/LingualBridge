/* ESP32-C3, loaded straight into SRAM by the ROM loader from flash offset 0; no second-stage bootloader.
   One 320K block of SRAM (0x3FC80000-0x3FCCFFFF on the data bus; the instruction bus sees it at +0x700000),
   split: code 128K (IRAM 0x40380000 = data 0x3FC80000), data + stack 64K, heap 128K. It stops below
   0x3FCD0000 because the ROM keeps its own data near the top of SRAM. With libstdc++ code grows fast
   (a sketch using most containers: ~50K), hence the larger code share.
   FLASH is the 4 MB SPI flash: the program image sits at its start, everything after it is free for data
   (_flash_free_start .. _flash_free_end, used by EEPROM.cpp). */
MEMORY {
  FLASH (r)  : ORIGIN = 0x0, LENGTH = 4M
  IRAM (rx)  : ORIGIN = 0x40380000, LENGTH = 128K
  DRAM (rw)  : ORIGIN = 0x3FCA0000, LENGTH = 64K
  HEAP (rw)  : ORIGIN = 0x3FCB0000, LENGTH = 128K
}
ENTRY(_start)
SECTIONS {
  .text : { KEEP(*(.text.start)) *(.text .text.*) } > IRAM
  .data : {
    /* small data first: gp = __global_pointer$ reaches +-2 KB around it in one instruction */
    __global_pointer$ = . + 0x800;
    *(.srodata .srodata.* .sdata .sdata.*)
    *(.rodata .rodata.*)
    . = ALIGN(4);
    __init_array_start = .;
    KEEP(*(.preinit_array)) KEEP(*(SORT(.init_array.*))) KEEP(*(.init_array .ctors))
    __init_array_end = .;
    *(.data .data.*)
  } > DRAM

  /* Thread-local storage (picolibc keeps errno here). One thread: the startup code points tp at
     __tls_base and zeroes .tbss. RISC-V: tp is the start of the block, .tdata then .tbss. */
  .tdata : { *(.tdata .tdata.* .gnu.linkonce.td.*) } > DRAM
  .tbss (NOLOAD) : { *(.tbss .tbss.* .gnu.linkonce.tb.*) *(.tcommon) } > DRAM
  __tls_base   = SIZEOF(.tdata) ? ADDR(.tdata) : ADDR(.tbss);
  __tbss_start = ADDR(.tbss);
  __tbss_size  = SIZEOF(.tbss);
  .tbss_space (NOLOAD) : { . = ADDR(.tbss); . = . + SIZEOF(.tbss); } > DRAM   /* ld.bfd allots no room for .tbss */

  .bss (NOLOAD) : { _bss = .; *(.bss .bss.* .sbss .sbss.* COMMON) . = ALIGN(4); _ebss = .; } > DRAM
  _stack_top = ORIGIN(DRAM) + LENGTH(DRAM);
  _heap_start = ORIGIN(HEAP);
  _heap_end = ORIGIN(HEAP) + LENGTH(HEAP);

  /* Flash taken by the image esptool elf2image writes at 0x0: 24-byte header, an 8-byte header per
     segment (.text, .data, .tdata), the segments, checksum padding (<= 16) and the appended SHA-256 (32).
     Rounded up to a whole 4 KB sector, since erasing is per sector. A larger program moves it up,
     so data stored at a fixed offset can end up under the code: keep the offset clear of growth. */
  _flash_image_end  = ORIGIN(FLASH) + 24 + 3 * 8 + SIZEOF(.text) + SIZEOF(.data) + SIZEOF(.tdata) + 16 + 32;
  _flash_free_start = ALIGN(_flash_image_end, 0x1000);
  _flash_free_end   = ORIGIN(FLASH) + LENGTH(FLASH);
  ASSERT(_flash_free_start < _flash_free_end, "program image does not fit in flash")

  /* exceptions are off: no unwinding tables (libstdc++ objects still carry them) */
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) *(.gcc_except_table*) *(.fini_array*) }
}
