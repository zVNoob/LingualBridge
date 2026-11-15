// heap.cpp -- malloc / calloc / realloc / free and operator new / delete for the bare-metal ESP32-C3.
//
// First fit over an implicit list: every block starts with an 8-byte header (payload size, state),
// blocks are contiguous from _heap_start to _heap_end (link.ld). Payloads are 8-byte aligned.
// Neighbouring free blocks are merged on free (forward) and while searching (any run of free
// blocks), so fragmentation stays bounded without a separate free list. Searching is O(blocks),
// fine for the few hundred allocations a sketch makes. Not interrupt-safe (nothing here uses interrupts).
// Declared in Arduino.h; the startup code in Arduino.cpp calls __heap_init() before anything can allocate.
#include "Arduino.h"

extern "C" uint8_t _heap_start[], _heap_end[];

namespace {
constexpr uint32_t USED = 0xA110C8EDu, FREE = 0xF4EEB10Cu;   // state doubles as a corruption check
constexpr uint32_t ALIGNED = 0xA119ED00u;   // fake header before an aligned_alloc payload: size = offset back to the block
struct Hdr { uint32_t size; uint32_t state; };               // size: payload bytes, multiple of 8
static_assert(sizeof(Hdr) == 8, "header keeps payloads 8-byte aligned");

Hdr * first() { return (Hdr *)_heap_start; }
uint8_t * end_() { return _heap_end; }
Hdr * next(Hdr * b) { return (Hdr *)((uint8_t *)(b + 1) + b->size); }
bool  in_heap(Hdr * b) { return (uint8_t *)b >= _heap_start && (uint8_t *)(b + 1) <= end_(); }

void merge_following(Hdr * b) {   // absorb the free blocks right after b
    for (Hdr * n = next(b); (uint8_t *)n < end_() && n->state == FREE; n = next(b))
        b->size += sizeof(Hdr) + n->size;
}
void split(Hdr * b, uint32_t n) {   // keep n bytes in b, the rest becomes a free block (if worth one)
    if (b->size >= n + sizeof(Hdr) + 8) {
        Hdr * r = (Hdr *)((uint8_t *)(b + 1) + n);
        r->size = b->size - n - sizeof(Hdr);
        r->state = FREE;
        b->size = n;
    }
}
uint32_t round8(size_t n) { return (uint32_t)((n + 7) & ~(size_t)7); }
Hdr * header_of(void * p) {         // nullptr for anything that is not a live block
    Hdr * b = (Hdr *)p - 1;
    if (p && in_heap(b) && b->state == ALIGNED) { p = (uint8_t *)p - b->size; b = (Hdr *)p - 1; }
    return p && in_heap(b) && ((uintptr_t)p & 7) == 0 && b->state == USED ? b : nullptr;
}
}   // namespace

extern "C" {
void __heap_init() {                // called by __arduino_main before global constructors
    Hdr * b = first();
    b->size = (uint32_t)(end_() - _heap_start) - sizeof(Hdr);
    b->state = FREE;
}
void * malloc(size_t want) {
    if (want == 0) want = 1;
    if (want > (size_t)(end_() - _heap_start)) return nullptr;
    const uint32_t n = round8(want);
    for (Hdr * b = first(); (uint8_t *)b < end_(); b = next(b)) {
        if (b->state != FREE) continue;
        merge_following(b);
        if (b->size < n) continue;
        split(b, n);
        b->state = USED;
        return b + 1;
    }
    return nullptr;
}
void free(void * p) {
    Hdr * b = header_of(p);
    if (!b) return;                 // nullptr, a double free or a stray pointer: ignore
    if (b + 1 != p) ((Hdr *)p - 1)->state = 0;   // aligned: retire the fake header
    b->state = FREE;
    merge_following(b);
}
// alignment above 8: over-allocate, and put a fake header right before the aligned payload
void * aligned_alloc(size_t align, size_t want) {
    if (align <= 8) return malloc(want);
    if (align & (align - 1)) return nullptr;
    uint8_t * raw = (uint8_t *)malloc(want + align + sizeof(Hdr));
    if (!raw) return nullptr;
    uint8_t * p = (uint8_t *)(((uintptr_t)raw + sizeof(Hdr) + align - 1) & ~(uintptr_t)(align - 1));
    Hdr * h = (Hdr *)p - 1;
    h->size = (uint32_t)(p - raw);
    h->state = ALIGNED;
    return p;
}
void * memalign(size_t align, size_t want) { return aligned_alloc(align, want); }
int posix_memalign(void ** out, size_t align, size_t want) {
    if (align < sizeof(void *) || (align & (align - 1))) return 22;   // EINVAL
    void * p = aligned_alloc(align, want);
    if (!p) return 12;                                                // ENOMEM
    *out = p; return 0;
}
void * calloc(size_t count, size_t size) {
    if (size && count > (size_t)-1 / size) return nullptr;
    void * p = malloc(count * size);
    if (p) memset(p, 0, count * size);
    return p;
}
void * realloc(void * p, size_t want) {
    if (!p) return malloc(want);
    if (want == 0) { free(p); return nullptr; }
    Hdr * b = header_of(p);
    if (!b) return nullptr;
    if (b + 1 != p) {                // from aligned_alloc: move it to a plain block
        const size_t have = b->size - (size_t)((uint8_t *)p - (uint8_t *)(b + 1));
        void * q = malloc(want);
        if (q) { memcpy(q, p, have < want ? have : want); free(p); }
        return q;
    }
    const uint32_t n = round8(want);
    if (n <= b->size) {             // shrink: the cut-off tail joins any free block after it
        split(b, n);
        if ((uint8_t *)next(b) < end_() && next(b)->state == FREE) merge_following(next(b));
        return p;
    }
    // grow in place into free neighbours
    b->state = FREE; merge_following(b); b->state = USED;
    if (b->size >= n) { split(b, n); return p; }
    void * q = malloc(want);
    if (q) { memcpy(q, p, b->size); free(p); }
    return q;                        // on failure the old block is left as it was
}
}

size_t freeHeap() {
    size_t f = 0;
    for (Hdr * b = first(); (uint8_t *)b < end_(); b = next(b))
        if (b->state == FREE) { merge_following(b); f += b->size; }   // merged, so freed headers count as free
    return f;
}
size_t largestFreeBlock() {
    size_t m = 0;
    for (Hdr * b = first(); (uint8_t *)b < end_(); b = next(b))
        if (b->state == FREE) { merge_following(b); if (b->size > m) m = b->size; }
    return m;
}

// C++: no exceptions, so a failed new returns nullptr. All forms defined here, so libsupc++'s
// throwing ones (and the unwinder they bring) stay out of the link.
void * operator new(size_t n) { return malloc(n); }
void * operator new[](size_t n) { return malloc(n); }
void * operator new(size_t n, const std::nothrow_t &) noexcept { return malloc(n); }
void * operator new[](size_t n, const std::nothrow_t &) noexcept { return malloc(n); }
void operator delete(void * p) noexcept { free(p); }
void operator delete[](void * p) noexcept { free(p); }
void operator delete(void * p, size_t) noexcept { free(p); }
void operator delete[](void * p, size_t) noexcept { free(p); }
void operator delete(void * p, const std::nothrow_t &) noexcept { free(p); }
void operator delete[](void * p, const std::nothrow_t &) noexcept { free(p); }
void * operator new(size_t n, std::align_val_t a) { return aligned_alloc((size_t)a, n); }
void * operator new[](size_t n, std::align_val_t a) { return aligned_alloc((size_t)a, n); }
void * operator new(size_t n, std::align_val_t a, const std::nothrow_t &) noexcept { return aligned_alloc((size_t)a, n); }
void * operator new[](size_t n, std::align_val_t a, const std::nothrow_t &) noexcept { return aligned_alloc((size_t)a, n); }
void operator delete(void * p, std::align_val_t) noexcept { free(p); }
void operator delete[](void * p, std::align_val_t) noexcept { free(p); }
void operator delete(void * p, size_t, std::align_val_t) noexcept { free(p); }
void operator delete[](void * p, size_t, std::align_val_t) noexcept { free(p); }
void operator delete(void * p, std::align_val_t, const std::nothrow_t &) noexcept { free(p); }
void operator delete[](void * p, std::align_val_t, const std::nothrow_t &) noexcept { free(p); }
