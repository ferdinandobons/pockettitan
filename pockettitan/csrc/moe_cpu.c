/* CPU computation of routed experts stored as pc-blob-v1 (pockettitan/pack_pc.py) in host memory, with the
 * same numerics as the fused GPU kernel + PyTorch glue of pockettitan/fast.py:
 *   gu = bf16(W_gu x)  act = bf16(bf16(silu(g)) * u)  y_e = bf16(W_down act)
 *   out = sum_e float(bf16(y_e * bf16(w_e)))            (fp32 sum; only the order of fp32 sums differs)
 * Blob of one matrix [OUT, IN]: int32 words [OUT, IN/8] (nibble j of word c = input 8c+j), bf16 scales
 * [OUT, IN/G], bf16 biases [OUT, IN/G] (group size G = 32 or 64);  w = s*q + b.  Build: see pockettitan/cpu_ext.py.  MIT licence. */
#include <stdint.h>
#include <string.h>
#include <math.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

static inline float bf2f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
static inline float rbf(float f) { return bf2f(f2bf(f)); }

/* one output row: sum_g s_g * (q . x)_g + b_g * xsum_g */
static float row_dot(const uint8_t *blob, int OUT, int IN, int o, const float *x, const float *xsum, int G) {
    const int NW = IN / 8, NG = IN / G, WG = G / 8;
    const uint32_t *w = (const uint32_t *)blob + (int64_t)o * NW;
    const uint16_t *s = (const uint16_t *)(blob + (int64_t)OUT * NW * 4) + (int64_t)o * NG;
    const uint16_t *b = s + (int64_t)OUT * NG;
    float bias = 0.f;
#if defined(__AVX2__)
    const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28), m = _mm256_set1_epi32(15);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < NG; g++) {
        __m256 d0 = _mm256_setzero_ps(), d1 = _mm256_setzero_ps();
        const uint32_t *wg = w + g * WG;
        const float *xg = x + g * G;
        for (int c = 0; c < WG; c += 2) {
            __m256i q0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)wg[c]), sh), m);
            __m256i q1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)wg[c + 1]), sh), m);
            d0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q0), _mm256_loadu_ps(xg + c * 8), d0);
            d1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xg + c * 8 + 8), d1);
        }
        acc = _mm256_fmadd_ps(_mm256_add_ps(d0, d1), _mm256_set1_ps(bf2f(s[g])), acc);
        bias += bf2f(b[g]) * xsum[g];
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo) + bias;
#else
    float acc = 0.f;
    for (int g = 0; g < NG; g++) {
        float d = 0.f;
        for (int c = 0; c < WG; c++) {
            uint32_t wd = w[g * WG + c];
            for (int j = 0; j < 8; j++) d += (float)((wd >> (4 * j)) & 15u) * x[g * G + c * 8 + j];
        }
        acc += d * bf2f(s[g]);
        bias += bf2f(b[g]) * xsum[g];
    }
    return acc + bias;
#endif
}

#define MAXE 64
/* h: bf16 [D]; addrs: n blob base addresses; w: n router weights (fp32); out: fp32 [D] (overwritten); G: group
 * size (32 or 64). scratch: fp32 >= D + D/G + 1 + n*(2I + I + I/G + 1 + D).  Returns 0, or -1 for bad arguments. */
EXPORT int moe_cpu(const uint16_t *h, const int64_t *addrs, const float *w, int n, int D, int I,
                   int64_t gu_bytes, float *out, float *scratch, int nthreads, int G) {
    if (n <= 0) { memset(out, 0, sizeof(float) * D); return 0; }
    if (n > MAXE || (G != 32 && G != 64) || D % G || I % G) return -1;
    float *x = scratch, *xs = x + D, *gu = xs + D / G + 1, *act = gu + (int64_t)n * 2 * I,
          *as = act + (int64_t)n * I, *y = as + (int64_t)n * (I / G + 1);
    for (int i = 0; i < D; i++) x[i] = bf2f(h[i]);
    for (int g = 0; g < D / G; g++) { float t = 0; for (int j = 0; j < G; j++) t += x[g * G + j]; xs[g] = t; }
    const int R1 = n * 2 * I, R2 = n * D;
    int r, o;
#pragma omp parallel num_threads(nthreads) private(r, o)
    {
#pragma omp for schedule(static)
        for (r = 0; r < R1; r++) {
            int e = r / (2 * I), o = r % (2 * I);
            gu[r] = rbf(row_dot((const uint8_t *)(intptr_t)addrs[e], 2 * I, D, o, x, xs, G));
        }
#pragma omp for schedule(static)
        for (r = 0; r < n * I; r++) {
            int e = r / I, i = r % I;
            float g = gu[(int64_t)e * 2 * I + i], u = gu[(int64_t)e * 2 * I + I + i];
            act[r] = rbf(rbf(g / (1.f + expf(-g))) * u);
        }
#pragma omp for schedule(static)
        for (r = 0; r < n * (I / G); r++) {
            int e = r / (I / G), g = r % (I / G);
            float t = 0; for (int j = 0; j < G; j++) t += act[(int64_t)e * I + g * G + j];
            as[(int64_t)e * (I / G + 1) + g] = t;
        }
#pragma omp for schedule(static)
        for (r = 0; r < R2; r++) {
            int e = r / D, oo = r % D;
            y[r] = rbf(row_dot((const uint8_t *)(intptr_t)addrs[e] + gu_bytes, D, I, oo,
                               act + (int64_t)e * I, as + (int64_t)e * (I / G + 1), G));
        }
#pragma omp for schedule(static)
        for (o = 0; o < D; o++) {
            float t = 0;
            for (int e = 0; e < n; e++) t += rbf(y[(int64_t)e * D + o] * rbf(w[e]));
            out[o] = t;
        }
    }
    return 0;
}

/* Host-function form for a node inside a CUDA graph (cudaLaunchHostFunc): the routed experts of one layer
 * that are not in VRAM ([A0, A1)) are computed here; inds/h/sc were copied to pinned memory by the GPU
 * earlier in the same stream, y is copied back by the GPU after this node. */
typedef struct {
    const uint16_t *h; const int64_t *inds; const int64_t *tab_row; const float *sc;
    int64_t A0, A1, gu_bytes; int k, D, I, nthreads; float *y; float *scratch; int64_t uses; int64_t calls; int G;
} cb_args;

EXPORT void moe_cpu_cb(void *p) {
    cb_args *a = (cb_args *)p;
    int64_t addrs[MAXE]; float w[MAXE]; int n = 0;
    for (int j = 0; j < a->k && j < MAXE; j++) {
        int64_t ad = a->tab_row[a->inds[j]];
        if (ad != 0 && (ad < a->A0 || ad >= a->A1)) { addrs[n] = ad; w[n] = a->sc[j]; n++; }
    }
    a->uses += n; a->calls += 1;
    if (moe_cpu(a->h, addrs, w, n, a->D, a->I, a->gu_bytes, a->y, a->scratch, a->nthreads, a->G) != 0)
        for (int i = 0; i < a->D; i++) a->y[i] = NAN;  /* bad arguments: poison the output, never a stale one */
}
