/* Loaded straight into SRAM by the ROM loader from flash offset 0; no second-stage bootloader. */
MEMORY {
  IRAM (rx)  : ORIGIN = 0x40380000, LENGTH = 64K
  DRAM (rw)  : ORIGIN = 0x3FC90000, LENGTH = 64K
}
ENTRY(_start)
SECTIONS {
  .text : { *(.text.start) *(.text .text.*) } > IRAM
  .data : { *(.rodata .rodata.* .srodata .srodata.*) *(.data .data.* .sdata .sdata.*) } > DRAM
  .bss (NOLOAD) : { _bss = .; *(.bss .bss.* .sbss .sbss.* COMMON) . = ALIGN(4); _ebss = .; } > DRAM
  _stack_top = ORIGIN(DRAM) + LENGTH(DRAM);
  /DISCARD/ : { *(.comment) *(.riscv.attributes) *(.note*) *(.eh_frame*) }
}
