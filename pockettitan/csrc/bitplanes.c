/* Expert blobs stored as nested bit planes ("pc-blob-v2", pockettitan/planes.py). MIT licence.
 * RAM/VRAM slot (pc-blob-v1):  codes1 | scales1 | biases1 | codes2 | scales2 | biases2      (4-bit codes)
 * file blob   (pc-blob-v2):  top 3 bits of codes1+codes2 | scales1 | scales2 | biases1 | biases2 | low bit of codes
 * Same size. A 3-bit read is the prefix up to biases2; an upgrade reads biases1..end. The 3-bit slot has low bits 0
 * and biases bf16(b + bf16(s/2)) (bucket midpoint), as the DROP=1 path of pockettitan/kernels.py. */
#include <stdint.h>
#include <string.h>
#if defined(__BMI2__) || (defined(_MSC_VER) && defined(__AVX2__))
#include <immintrin.h>
#define HAVE_BMI2 1
#endif
/* Decode path: SSE shifts instead of pdep, which is microcoded (~100 cycles) on AMD before Zen 3. */
#if defined(__SSE4_1__) || defined(__AVX2__)
#include <immintrin.h>
#define HAVE_SSE 1
/* 12 bytes = 32 three-bit fields -> bits 1-3 of 32 nibbles (reads 16 bytes: never the end of a file blob) */
static inline __m128i top32(const uint8_t *t) {
    __m128i x = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)t), _mm_setr_epi8(0, 1, 1, 2, 3, 4, 4, 5, 6, 7, 7, 8, 9, 10, 10, 11));
    x = _mm_blend_epi16(x, _mm_srli_epi16(x, 4), 0xAA);
    __m128i a = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(0x0007)), 1), b = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(0x0038)), 2);
    __m128i c = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(0x01C0)), 3), d = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(0x0E00)), 4);
    return _mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d));
}
/* 4 bytes = 32 bits -> bit 0 of 32 nibbles */
static inline __m128i low32(const uint8_t *l) {
    int v; memcpy(&v, l, 4);
    __m128i x = _mm_unpacklo_epi8(_mm_cvtsi32_si128(v), _mm_setzero_si128());   /* 4 bytes in 16-bit lanes */
    x = _mm_unpacklo_epi16(x, x);
    x = _mm_blend_epi16(x, _mm_srli_epi16(x, 4), 0xAA);
    __m128i a = _mm_and_si128(x, _mm_set1_epi16(1)), b = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(2)), 3);
    __m128i c = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(4)), 6), d = _mm_slli_epi16(_mm_and_si128(x, _mm_set1_epi16(8)), 9);
    return _mm_or_si128(_mm_or_si128(a, b), _mm_or_si128(c, d));
}
#endif
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static inline uint64_t ext3(uint64_t w) {
#ifdef HAVE_BMI2
    return _pext_u64(w, 0xEEEEEEEEEEEEEEEEull);
#else
    uint64_t r = 0; for (int j = 0; j < 16; j++) r |= ((w >> (4 * j + 1)) & 7ull) << (3 * j); return r;
#endif
}
static inline uint64_t dep3(uint64_t v) {
#ifdef HAVE_BMI2
    return _pdep_u64(v, 0xEEEEEEEEEEEEEEEEull);
#else
    uint64_t r = 0; for (int j = 0; j < 16; j++) r |= ((v >> (3 * j)) & 7ull) << (4 * j + 1); return r;
#endif
}
static inline uint16_t ext1(uint64_t w) {
#ifdef HAVE_BMI2
    return (uint16_t)_pext_u64(w, 0x1111111111111111ull);
#else
    uint16_t r = 0; for (int j = 0; j < 16; j++) r |= (uint16_t)(((w >> (4 * j)) & 1ull) << j); return r;
#endif
}
static inline uint64_t dep1(uint16_t v) {
#ifdef HAVE_BMI2
    return _pdep_u64(v, 0x1111111111111111ull);
#else
    uint64_t r = 0; for (int j = 0; j < 16; j++) r |= (uint64_t)((v >> j) & 1u) << (4 * j); return r;
#endif
}
static inline float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) {
    uint32_t u; memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return (uint16_t)(u >> 16);
}

/* c1, c2: code bytes of the two matrices (multiples of 8); s1, s2: bytes of their scales (= of their biases) */
EXPORT void planes_pack(const uint8_t *slot, uint8_t *file, int64_t c1, int64_t s1, int64_t c2, int64_t s2) {
    const uint8_t *m2 = slot + c1 + 2 * s1;
    uint8_t *t = file, *sc = file + (c1 + c2) / 4 * 3, *bi = sc + s1 + s2, *l = bi + s1 + s2;
    for (int part = 0; part < 2; part++) {
        const uint8_t *c = part ? m2 : slot;
        for (int64_t i = 0, n = (part ? c2 : c1) / 8; i < n; i++) {
            uint64_t w, v; uint16_t b;
            memcpy(&w, c + 8 * i, 8); v = ext3(w); b = ext1(w);
            memcpy(t, &v, 6); t += 6; memcpy(l, &b, 2); l += 2;
        }
    }
    memcpy(sc, slot + c1, s1); memcpy(sc + s1, m2 + c2, s2);
    memcpy(bi, slot + c1 + s1, s1); memcpy(bi + s1, m2 + c2 + s2, s2);
}

static void low_biases(uint8_t *dst, const uint8_t *sc, const uint8_t *bi, int64_t n) {
    for (int64_t i = 0; i < n; i += 2) {
        uint16_t s, b, r; memcpy(&s, sc + i, 2); memcpy(&b, bi + i, 2);
        r = f2bf(bf2f(b) + bf2f(f2bf(bf2f(s) * 0.5f))); memcpy(dst + i, &r, 2);
    }
}

/* file prefix (low = 1: up to biases2) or whole file blob (low = 0) -> slot */
EXPORT void planes_unpack(const uint8_t *file, uint8_t *slot, int64_t c1, int64_t s1, int64_t c2, int64_t s2, int low) {
    uint8_t *m2 = slot + c1 + 2 * s1;
    const uint8_t *t = file, *sc = file + (c1 + c2) / 4 * 3, *bi = sc + s1 + s2, *l = bi + s1 + s2;
    for (int part = 0; part < 2; part++) {
        uint8_t *c = part ? m2 : slot;
        int64_t i = 0, n = (part ? c2 : c1) / 8;
#ifdef HAVE_SSE
        for (; i + 2 <= n; i += 2, t += 12) {
            __m128i w = top32(t);
            if (!low) { w = _mm_or_si128(w, low32(l)); l += 4; }
            _mm_storeu_si128((__m128i *)(c + 8 * i), w);
        }
#endif
        for (; i < n; i++) {
            uint64_t v = 0, w; memcpy(&v, t, 6); t += 6; w = dep3(v);
            if (!low) { uint16_t b; memcpy(&b, l, 2); l += 2; w |= dep1(b); }
            memcpy(c + 8 * i, &w, 8);
        }
    }
    memcpy(slot + c1, sc, s1); memcpy(m2 + c2, sc + s1, s2);
    if (low) { low_biases(slot + c1 + s1, sc, bi, s1); low_biases(m2 + c2 + s2, sc + s1, bi + s1, s2); }
    else { memcpy(slot + c1 + s1, bi, s1); memcpy(m2 + c2 + s2, bi + s1, s2); }
}

/* tail = file blob from biases1 on; 3-bit slot -> exact 4-bit slot */
EXPORT void planes_upgrade(const uint8_t *tail, uint8_t *slot, int64_t c1, int64_t s1, int64_t c2, int64_t s2) {
    uint8_t *m2 = slot + c1 + 2 * s1;
    const uint8_t *l = tail + s1 + s2;
    for (int part = 0; part < 2; part++) {
        uint8_t *c = part ? m2 : slot;
        int64_t i = 0, n = (part ? c2 : c1) / 8;
#ifdef HAVE_SSE
        for (; i + 2 <= n; i += 2, l += 4) {
            __m128i *p = (__m128i *)(c + 8 * i);
            _mm_storeu_si128(p, _mm_or_si128(_mm_loadu_si128(p), low32(l)));
        }
#endif
        for (; i < n; i++) {
            uint64_t w; uint16_t b; memcpy(&w, c + 8 * i, 8); memcpy(&b, l, 2); l += 2;
            w |= dep1(b); memcpy(c + 8 * i, &w, 8);
        }
    }
    memcpy(slot + c1 + s1, tail, s1); memcpy(m2 + c2 + s2, tail + s1, s2);
}
