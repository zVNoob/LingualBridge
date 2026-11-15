// atomic.cpp -- the __atomic_* functions GCC calls for std::atomic on the ESP32-C3.
// The core has no 'A' extension (no atomic instructions), so GCC emits calls instead. There is one
// core, so masking interrupts around the read-modify-write makes it atomic -- what ESP-IDF does.
// GCC will not let C++ define its builtins by name, so each is declared under another name and
// given the real symbol with an asm label. (used: the callers are often library code LTO cannot see.)
#include <stdint.h>

namespace {
inline uint32_t irq_save() { uint32_t m; __asm__ volatile("csrrci %0, mstatus, 8" : "=r"(m)); return m; }
inline void irq_restore(uint32_t m) { __asm__ volatile("csrw mstatus, %0" :: "r"(m)); }

template <class T> T load(const volatile void * p) { auto m = irq_save(); T v = *(const volatile T *)p; irq_restore(m); return v; }
template <class T> void store(volatile void * p, T v) { auto m = irq_save(); *(volatile T *)p = v; irq_restore(m); }
template <class T> T exchange(volatile void * p, T v) { auto m = irq_save(); T o = *(volatile T *)p; *(volatile T *)p = v; irq_restore(m); return o; }
template <class T> bool cas(volatile void * p, void * expected, T desired) {
    auto m = irq_save();
    const T cur = *(volatile T *)p;
    const bool ok = cur == *(T *)expected;
    if (ok) *(volatile T *)p = desired; else *(T *)expected = cur;
    irq_restore(m);
    return ok;
}
enum class Op { add, sub, and_, or_, xor_, nand };
template <class T, Op op> T apply(T a, T b) {
    switch (op) {
    case Op::add: return a + b;   case Op::sub: return a - b;   case Op::and_: return a & b;
    case Op::or_: return a | b;   case Op::xor_: return a ^ b;  default: return ~(a & b);
    }
}
// fetch_op returns the old value, op_fetch the new one
template <class T, Op op, bool old> T rmw(volatile void * p, T v) {
    auto m = irq_save(); const T o = *(volatile T *)p, n = apply<T, op>(o, v); *(volatile T *)p = n; irq_restore(m);
    return old ? o : n;
}
}

extern "C" {

// 1-byte
[[gnu::used]] uint8_t a_load_1(const volatile void * p, int) __asm__("__atomic_load_1");
uint8_t a_load_1(const volatile void * p, int) { return load<uint8_t>(p); }
[[gnu::used]] void a_store_1(volatile void * p, uint8_t v, int) __asm__("__atomic_store_1");
void a_store_1(volatile void * p, uint8_t v, int) { store<uint8_t>(p, v); }
[[gnu::used]] uint8_t a_exchange_1(volatile void * p, uint8_t v, int) __asm__("__atomic_exchange_1");
uint8_t a_exchange_1(volatile void * p, uint8_t v, int) { return exchange<uint8_t>(p, v); }
[[gnu::used]] bool a_cas_1(volatile void * p, void * e, uint8_t d, bool, int, int) __asm__("__atomic_compare_exchange_1");
bool a_cas_1(volatile void * p, void * e, uint8_t d, bool, int, int) { return cas<uint8_t>(p, e, d); }
[[gnu::used]] uint8_t a_fetch_add_1(volatile void * p, uint8_t v, int) __asm__("__atomic_fetch_add_1");
uint8_t a_fetch_add_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::add, true>(p, v); }
[[gnu::used]] uint8_t a_add_fetch_1(volatile void * p, uint8_t v, int) __asm__("__atomic_add_fetch_1");
uint8_t a_add_fetch_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::add, false>(p, v); }
[[gnu::used]] uint8_t a_fetch_sub_1(volatile void * p, uint8_t v, int) __asm__("__atomic_fetch_sub_1");
uint8_t a_fetch_sub_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::sub, true>(p, v); }
[[gnu::used]] uint8_t a_sub_fetch_1(volatile void * p, uint8_t v, int) __asm__("__atomic_sub_fetch_1");
uint8_t a_sub_fetch_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::sub, false>(p, v); }
[[gnu::used]] uint8_t a_fetch_and_1(volatile void * p, uint8_t v, int) __asm__("__atomic_fetch_and_1");
uint8_t a_fetch_and_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::and_, true>(p, v); }
[[gnu::used]] uint8_t a_and_fetch_1(volatile void * p, uint8_t v, int) __asm__("__atomic_and_fetch_1");
uint8_t a_and_fetch_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::and_, false>(p, v); }
[[gnu::used]] uint8_t a_fetch_or_1(volatile void * p, uint8_t v, int) __asm__("__atomic_fetch_or_1");
uint8_t a_fetch_or_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::or_, true>(p, v); }
[[gnu::used]] uint8_t a_or_fetch_1(volatile void * p, uint8_t v, int) __asm__("__atomic_or_fetch_1");
uint8_t a_or_fetch_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::or_, false>(p, v); }
[[gnu::used]] uint8_t a_fetch_xor_1(volatile void * p, uint8_t v, int) __asm__("__atomic_fetch_xor_1");
uint8_t a_fetch_xor_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::xor_, true>(p, v); }
[[gnu::used]] uint8_t a_xor_fetch_1(volatile void * p, uint8_t v, int) __asm__("__atomic_xor_fetch_1");
uint8_t a_xor_fetch_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::xor_, false>(p, v); }
[[gnu::used]] uint8_t a_fetch_nand_1(volatile void * p, uint8_t v, int) __asm__("__atomic_fetch_nand_1");
uint8_t a_fetch_nand_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::nand, true>(p, v); }
[[gnu::used]] uint8_t a_nand_fetch_1(volatile void * p, uint8_t v, int) __asm__("__atomic_nand_fetch_1");
uint8_t a_nand_fetch_1(volatile void * p, uint8_t v, int) { return rmw<uint8_t, Op::nand, false>(p, v); }

// 2-byte
[[gnu::used]] uint16_t a_load_2(const volatile void * p, int) __asm__("__atomic_load_2");
uint16_t a_load_2(const volatile void * p, int) { return load<uint16_t>(p); }
[[gnu::used]] void a_store_2(volatile void * p, uint16_t v, int) __asm__("__atomic_store_2");
void a_store_2(volatile void * p, uint16_t v, int) { store<uint16_t>(p, v); }
[[gnu::used]] uint16_t a_exchange_2(volatile void * p, uint16_t v, int) __asm__("__atomic_exchange_2");
uint16_t a_exchange_2(volatile void * p, uint16_t v, int) { return exchange<uint16_t>(p, v); }
[[gnu::used]] bool a_cas_2(volatile void * p, void * e, uint16_t d, bool, int, int) __asm__("__atomic_compare_exchange_2");
bool a_cas_2(volatile void * p, void * e, uint16_t d, bool, int, int) { return cas<uint16_t>(p, e, d); }
[[gnu::used]] uint16_t a_fetch_add_2(volatile void * p, uint16_t v, int) __asm__("__atomic_fetch_add_2");
uint16_t a_fetch_add_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::add, true>(p, v); }
[[gnu::used]] uint16_t a_add_fetch_2(volatile void * p, uint16_t v, int) __asm__("__atomic_add_fetch_2");
uint16_t a_add_fetch_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::add, false>(p, v); }
[[gnu::used]] uint16_t a_fetch_sub_2(volatile void * p, uint16_t v, int) __asm__("__atomic_fetch_sub_2");
uint16_t a_fetch_sub_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::sub, true>(p, v); }
[[gnu::used]] uint16_t a_sub_fetch_2(volatile void * p, uint16_t v, int) __asm__("__atomic_sub_fetch_2");
uint16_t a_sub_fetch_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::sub, false>(p, v); }
[[gnu::used]] uint16_t a_fetch_and_2(volatile void * p, uint16_t v, int) __asm__("__atomic_fetch_and_2");
uint16_t a_fetch_and_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::and_, true>(p, v); }
[[gnu::used]] uint16_t a_and_fetch_2(volatile void * p, uint16_t v, int) __asm__("__atomic_and_fetch_2");
uint16_t a_and_fetch_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::and_, false>(p, v); }
[[gnu::used]] uint16_t a_fetch_or_2(volatile void * p, uint16_t v, int) __asm__("__atomic_fetch_or_2");
uint16_t a_fetch_or_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::or_, true>(p, v); }
[[gnu::used]] uint16_t a_or_fetch_2(volatile void * p, uint16_t v, int) __asm__("__atomic_or_fetch_2");
uint16_t a_or_fetch_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::or_, false>(p, v); }
[[gnu::used]] uint16_t a_fetch_xor_2(volatile void * p, uint16_t v, int) __asm__("__atomic_fetch_xor_2");
uint16_t a_fetch_xor_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::xor_, true>(p, v); }
[[gnu::used]] uint16_t a_xor_fetch_2(volatile void * p, uint16_t v, int) __asm__("__atomic_xor_fetch_2");
uint16_t a_xor_fetch_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::xor_, false>(p, v); }
[[gnu::used]] uint16_t a_fetch_nand_2(volatile void * p, uint16_t v, int) __asm__("__atomic_fetch_nand_2");
uint16_t a_fetch_nand_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::nand, true>(p, v); }
[[gnu::used]] uint16_t a_nand_fetch_2(volatile void * p, uint16_t v, int) __asm__("__atomic_nand_fetch_2");
uint16_t a_nand_fetch_2(volatile void * p, uint16_t v, int) { return rmw<uint16_t, Op::nand, false>(p, v); }

// 4-byte
[[gnu::used]] uint32_t a_load_4(const volatile void * p, int) __asm__("__atomic_load_4");
uint32_t a_load_4(const volatile void * p, int) { return load<uint32_t>(p); }
[[gnu::used]] void a_store_4(volatile void * p, uint32_t v, int) __asm__("__atomic_store_4");
void a_store_4(volatile void * p, uint32_t v, int) { store<uint32_t>(p, v); }
[[gnu::used]] uint32_t a_exchange_4(volatile void * p, uint32_t v, int) __asm__("__atomic_exchange_4");
uint32_t a_exchange_4(volatile void * p, uint32_t v, int) { return exchange<uint32_t>(p, v); }
[[gnu::used]] bool a_cas_4(volatile void * p, void * e, uint32_t d, bool, int, int) __asm__("__atomic_compare_exchange_4");
bool a_cas_4(volatile void * p, void * e, uint32_t d, bool, int, int) { return cas<uint32_t>(p, e, d); }
[[gnu::used]] uint32_t a_fetch_add_4(volatile void * p, uint32_t v, int) __asm__("__atomic_fetch_add_4");
uint32_t a_fetch_add_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::add, true>(p, v); }
[[gnu::used]] uint32_t a_add_fetch_4(volatile void * p, uint32_t v, int) __asm__("__atomic_add_fetch_4");
uint32_t a_add_fetch_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::add, false>(p, v); }
[[gnu::used]] uint32_t a_fetch_sub_4(volatile void * p, uint32_t v, int) __asm__("__atomic_fetch_sub_4");
uint32_t a_fetch_sub_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::sub, true>(p, v); }
[[gnu::used]] uint32_t a_sub_fetch_4(volatile void * p, uint32_t v, int) __asm__("__atomic_sub_fetch_4");
uint32_t a_sub_fetch_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::sub, false>(p, v); }
[[gnu::used]] uint32_t a_fetch_and_4(volatile void * p, uint32_t v, int) __asm__("__atomic_fetch_and_4");
uint32_t a_fetch_and_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::and_, true>(p, v); }
[[gnu::used]] uint32_t a_and_fetch_4(volatile void * p, uint32_t v, int) __asm__("__atomic_and_fetch_4");
uint32_t a_and_fetch_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::and_, false>(p, v); }
[[gnu::used]] uint32_t a_fetch_or_4(volatile void * p, uint32_t v, int) __asm__("__atomic_fetch_or_4");
uint32_t a_fetch_or_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::or_, true>(p, v); }
[[gnu::used]] uint32_t a_or_fetch_4(volatile void * p, uint32_t v, int) __asm__("__atomic_or_fetch_4");
uint32_t a_or_fetch_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::or_, false>(p, v); }
[[gnu::used]] uint32_t a_fetch_xor_4(volatile void * p, uint32_t v, int) __asm__("__atomic_fetch_xor_4");
uint32_t a_fetch_xor_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::xor_, true>(p, v); }
[[gnu::used]] uint32_t a_xor_fetch_4(volatile void * p, uint32_t v, int) __asm__("__atomic_xor_fetch_4");
uint32_t a_xor_fetch_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::xor_, false>(p, v); }
[[gnu::used]] uint32_t a_fetch_nand_4(volatile void * p, uint32_t v, int) __asm__("__atomic_fetch_nand_4");
uint32_t a_fetch_nand_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::nand, true>(p, v); }
[[gnu::used]] uint32_t a_nand_fetch_4(volatile void * p, uint32_t v, int) __asm__("__atomic_nand_fetch_4");
uint32_t a_nand_fetch_4(volatile void * p, uint32_t v, int) { return rmw<uint32_t, Op::nand, false>(p, v); }

// 8-byte
[[gnu::used]] uint64_t a_load_8(const volatile void * p, int) __asm__("__atomic_load_8");
uint64_t a_load_8(const volatile void * p, int) { return load<uint64_t>(p); }
[[gnu::used]] void a_store_8(volatile void * p, uint64_t v, int) __asm__("__atomic_store_8");
void a_store_8(volatile void * p, uint64_t v, int) { store<uint64_t>(p, v); }
[[gnu::used]] uint64_t a_exchange_8(volatile void * p, uint64_t v, int) __asm__("__atomic_exchange_8");
uint64_t a_exchange_8(volatile void * p, uint64_t v, int) { return exchange<uint64_t>(p, v); }
[[gnu::used]] bool a_cas_8(volatile void * p, void * e, uint64_t d, bool, int, int) __asm__("__atomic_compare_exchange_8");
bool a_cas_8(volatile void * p, void * e, uint64_t d, bool, int, int) { return cas<uint64_t>(p, e, d); }
[[gnu::used]] uint64_t a_fetch_add_8(volatile void * p, uint64_t v, int) __asm__("__atomic_fetch_add_8");
uint64_t a_fetch_add_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::add, true>(p, v); }
[[gnu::used]] uint64_t a_add_fetch_8(volatile void * p, uint64_t v, int) __asm__("__atomic_add_fetch_8");
uint64_t a_add_fetch_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::add, false>(p, v); }
[[gnu::used]] uint64_t a_fetch_sub_8(volatile void * p, uint64_t v, int) __asm__("__atomic_fetch_sub_8");
uint64_t a_fetch_sub_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::sub, true>(p, v); }
[[gnu::used]] uint64_t a_sub_fetch_8(volatile void * p, uint64_t v, int) __asm__("__atomic_sub_fetch_8");
uint64_t a_sub_fetch_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::sub, false>(p, v); }
[[gnu::used]] uint64_t a_fetch_and_8(volatile void * p, uint64_t v, int) __asm__("__atomic_fetch_and_8");
uint64_t a_fetch_and_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::and_, true>(p, v); }
[[gnu::used]] uint64_t a_and_fetch_8(volatile void * p, uint64_t v, int) __asm__("__atomic_and_fetch_8");
uint64_t a_and_fetch_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::and_, false>(p, v); }
[[gnu::used]] uint64_t a_fetch_or_8(volatile void * p, uint64_t v, int) __asm__("__atomic_fetch_or_8");
uint64_t a_fetch_or_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::or_, true>(p, v); }
[[gnu::used]] uint64_t a_or_fetch_8(volatile void * p, uint64_t v, int) __asm__("__atomic_or_fetch_8");
uint64_t a_or_fetch_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::or_, false>(p, v); }
[[gnu::used]] uint64_t a_fetch_xor_8(volatile void * p, uint64_t v, int) __asm__("__atomic_fetch_xor_8");
uint64_t a_fetch_xor_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::xor_, true>(p, v); }
[[gnu::used]] uint64_t a_xor_fetch_8(volatile void * p, uint64_t v, int) __asm__("__atomic_xor_fetch_8");
uint64_t a_xor_fetch_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::xor_, false>(p, v); }
[[gnu::used]] uint64_t a_fetch_nand_8(volatile void * p, uint64_t v, int) __asm__("__atomic_fetch_nand_8");
uint64_t a_fetch_nand_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::nand, true>(p, v); }
[[gnu::used]] uint64_t a_nand_fetch_8(volatile void * p, uint64_t v, int) __asm__("__atomic_nand_fetch_8");
uint64_t a_nand_fetch_8(volatile void * p, uint64_t v, int) { return rmw<uint64_t, Op::nand, false>(p, v); }
}
