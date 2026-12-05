// Focused High-Precision AVX-512 IFMA Squaring & HT-Safe Prover Benchmark
#define _GNU_SOURCE
#include <ctype.h>
#include <omp.h>
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define MOD_BITS 2048
#define MOD_BYTES 256
#define MOD_HEX 512
#define LIMBS52 40
#define MASK52 0x000fffffffffffffULL
#define CHECK_STEPS 2000
#define BENCH_STEPS 5000000ULL

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t mont_inv64(uint64_t n0) {
    uint64_t inv = n0;
    for (int i = 0; i < 6; i++) inv *= 2 - n0 * inv;
    return ~inv + 1;
}

static int read_json_field(const char *path, const char *key, char *out, size_t max) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return 0; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return 0; }
    buf[sz] = 0;
    fclose(f);

    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":", key);
    char *p = strstr(buf, pat);
    if (!p) { free(buf); return 0; }
    p += strlen(pat);
    while (*p == ' ' || *p == '"') p++;
    size_t i = 0;
    while (*p && *p != '"' && *p != ',' && *p != '\n' && *p != '}' && i + 1 < max) {
        out[i++] = *p++;
    }
    out[i] = 0;
    free(buf);
    return 1;
}

static void run_openssl_sqr(BIGNUM *y, const BIGNUM *N, BN_CTX *ctx, uint64_t steps) {
    for (uint64_t i = 0; i < steps; i++) {
        BN_mod_sqr(y, y, N, ctx);
    }
}

#if defined(__x86_64__)
static void bn_to_r52(uint64_t out[48], const BIGNUM *bn) {
    uint64_t raw[34] = {0};
    BN_bn2lebinpad(bn, (unsigned char *)raw, 256);
    memset(out, 0, 48 * sizeof(uint64_t));
    for (int i = 0; i < LIMBS52; i++) {
        int bit = i * 52, idx = bit >> 6, sh = bit & 63;
        uint64_t v = raw[idx] >> sh;
        if (sh > 12) v |= raw[idx + 1] << (64 - sh);
        out[i] = v & MASK52;
    }
}

static void r52_to_bn(BIGNUM *bn, const uint64_t in[48]) {
    uint64_t raw[34] = {0};
    for (int i = 0; i < LIMBS52; i++) {
        int bit = i * 52, idx = bit >> 6, sh = bit & 63;
        raw[idx] |= in[i] << sh;
        if (sh > 12) raw[idx + 1] |= in[i] >> (64 - sh);
    }
    BN_lebin2bn((const unsigned char *)raw, 34 * 8, bn);
}

/* =========================================================================
 * Kernel 1: Current Zero-Load Register-Pinned CIOS (vdf.c baseline)
 * ========================================================================= */
#define CIOS_PAIR(areg, idx0, idx1) do { \
    __m512i vai0 = _mm512_permutexvar_epi64(idx0, areg); \
    __m512i vai1 = _mm512_permutexvar_epi64(idx1, areg); \
    t0 = _mm512_madd52lo_epu64(t0, vai0, a0); \
    __m512i vm0 = _mm512_madd52lo_epu64(zero, t0, vinv); \
    t1 = _mm512_madd52lo_epu64(t1, vai0, a1); \
    t2 = _mm512_madd52lo_epu64(t2, vai0, a2); \
    t3 = _mm512_madd52lo_epu64(t3, vai0, a3); \
    t4 = _mm512_madd52lo_epu64(t4, vai0, a4); \
    vm0 = _mm512_permutexvar_epi64(zero, vm0); \
    t0 = _mm512_madd52lo_epu64(t0, vm0, n0); \
    __m512i vc0 = _mm512_maskz_srli_epi64(0x01, t0, 52); \
    t1 = _mm512_madd52lo_epu64(t1, vm0, n1); \
    t2 = _mm512_madd52lo_epu64(t2, vm0, n2); \
    t3 = _mm512_madd52lo_epu64(t3, vm0, n3); \
    t4 = _mm512_madd52lo_epu64(t4, vm0, n4); \
    t0 = _mm512_alignr_epi64(t1, t0, 1); \
    t0 = _mm512_add_epi64(t0, vc0); \
    t0 = _mm512_madd52hi_epu64(t0, vai0, a0); \
    t0 = _mm512_madd52hi_epu64(t0, vm0, n0); \
    t0 = _mm512_madd52lo_epu64(t0, vai1, a0); \
    __m512i vm1 = _mm512_madd52lo_epu64(zero, t0, vinv); \
    t1 = _mm512_alignr_epi64(t2, t1, 1); \
    t2 = _mm512_alignr_epi64(t3, t2, 1); \
    t3 = _mm512_alignr_epi64(t4, t3, 1); \
    t4 = _mm512_alignr_epi64(zero, t4, 1); \
    t1 = _mm512_madd52hi_epu64(t1, vai0, a1); \
    t2 = _mm512_madd52hi_epu64(t2, vai0, a2); \
    t3 = _mm512_madd52hi_epu64(t3, vai0, a3); \
    t4 = _mm512_madd52hi_epu64(t4, vai0, a4); \
    t1 = _mm512_madd52hi_epu64(t1, vm0, n1); \
    t2 = _mm512_madd52hi_epu64(t2, vm0, n2); \
    t3 = _mm512_madd52hi_epu64(t3, vm0, n3); \
    t4 = _mm512_madd52hi_epu64(t4, vm0, n4); \
    vm1 = _mm512_permutexvar_epi64(zero, vm1); \
    t0 = _mm512_madd52lo_epu64(t0, vm1, n0); \
    __m512i vc1 = _mm512_maskz_srli_epi64(0x01, t0, 52); \
    t1 = _mm512_madd52lo_epu64(t1, vai1, a1); \
    t2 = _mm512_madd52lo_epu64(t2, vai1, a2); \
    t3 = _mm512_madd52lo_epu64(t3, vai1, a3); \
    t4 = _mm512_madd52lo_epu64(t4, vai1, a4); \
    t1 = _mm512_madd52lo_epu64(t1, vm1, n1); \
    t2 = _mm512_madd52lo_epu64(t2, vm1, n2); \
    t3 = _mm512_madd52lo_epu64(t3, vm1, n3); \
    t4 = _mm512_madd52lo_epu64(t4, vm1, n4); \
    t0 = _mm512_alignr_epi64(t1, t0, 1); \
    t0 = _mm512_add_epi64(t0, vc1); \
    t0 = _mm512_madd52hi_epu64(t0, vai1, a0); \
    t0 = _mm512_madd52hi_epu64(t0, vm1, n0); \
    t1 = _mm512_alignr_epi64(t2, t1, 1); \
    t2 = _mm512_alignr_epi64(t3, t2, 1); \
    t3 = _mm512_alignr_epi64(t4, t3, 1); \
    t4 = _mm512_alignr_epi64(zero, t4, 1); \
    t1 = _mm512_madd52hi_epu64(t1, vai1, a1); \
    t2 = _mm512_madd52hi_epu64(t2, vai1, a2); \
    t3 = _mm512_madd52hi_epu64(t3, vai1, a3); \
    t4 = _mm512_madd52hi_epu64(t4, vai1, a4); \
    t1 = _mm512_madd52hi_epu64(t1, vm1, n1); \
    t2 = _mm512_madd52hi_epu64(t2, vm1, n2); \
    t3 = _mm512_madd52hi_epu64(t3, vm1, n3); \
    t4 = _mm512_madd52hi_epu64(t4, vm1, n4); \
} while (0)

__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_curr(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    __m512i idx0 = zero, idx1 = _mm512_set1_epi64(1);
    __m512i idx2 = _mm512_set1_epi64(2), idx3 = _mm512_set1_epi64(3);
    __m512i idx4 = _mm512_set1_epi64(4), idx5 = _mm512_set1_epi64(5);
    __m512i idx6 = _mm512_set1_epi64(6), idx7 = _mm512_set1_epi64(7);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        CIOS_PAIR(a0, idx0, idx1); CIOS_PAIR(a0, idx2, idx3);
        CIOS_PAIR(a0, idx4, idx5); CIOS_PAIR(a0, idx6, idx7);
        CIOS_PAIR(a1, idx0, idx1); CIOS_PAIR(a1, idx2, idx3);
        CIOS_PAIR(a1, idx4, idx5); CIOS_PAIR(a1, idx6, idx7);
        CIOS_PAIR(a2, idx0, idx1); CIOS_PAIR(a2, idx2, idx3);
        CIOS_PAIR(a2, idx4, idx5); CIOS_PAIR(a2, idx6, idx7);
        CIOS_PAIR(a3, idx0, idx1); CIOS_PAIR(a3, idx2, idx3);
        CIOS_PAIR(a3, idx4, idx5); CIOS_PAIR(a3, idx6, idx7);
        CIOS_PAIR(a4, idx0, idx1); CIOS_PAIR(a4, idx2, idx3);
        CIOS_PAIR(a4, idx4, idx5); CIOS_PAIR(a4, idx6, idx7);

        do {
            __m512i c0 = _mm512_srli_epi64(t0, 52), c1 = _mm512_srli_epi64(t1, 52);
            __m512i c2 = _mm512_srli_epi64(t2, 52), c3 = _mm512_srli_epi64(t3, 52);
            __m512i c4 = _mm512_srli_epi64(t4, 52);
            t0 = _mm512_and_si512(t0, vmask52); t1 = _mm512_and_si512(t1, vmask52);
            t2 = _mm512_and_si512(t2, vmask52); t3 = _mm512_and_si512(t3, vmask52);
            t4 = _mm512_and_si512(t4, vmask52);
            t4 = _mm512_add_epi64(t4, _mm512_alignr_epi64(c4, c3, 7));
            t3 = _mm512_add_epi64(t3, _mm512_alignr_epi64(c3, c2, 7));
            t2 = _mm512_add_epi64(t2, _mm512_alignr_epi64(c2, c1, 7));
            t1 = _mm512_add_epi64(t1, _mm512_alignr_epi64(c1, c0, 7));
            t0 = _mm512_add_epi64(t0, _mm512_alignr_epi64(c0, zero, 7));
        } while (_mm512_test_epi64_mask(t0, vnot52) | _mm512_test_epi64_mask(t1, vnot52) |
                 _mm512_test_epi64_mask(t2, vnot52) | _mm512_test_epi64_mask(t3, vnot52) |
                 _mm512_test_epi64_mask(t4, vnot52));

        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * Kernel 2: ifma_cios_or_norm — Single vpord + 1 vptestmq unlikely 2nd carry
 * ========================================================================= */
#define CARRY_NORM_FAST() do { \
    __m512i c0 = _mm512_srli_epi64(t0, 52), c1 = _mm512_srli_epi64(t1, 52); \
    __m512i c2 = _mm512_srli_epi64(t2, 52), c3 = _mm512_srli_epi64(t3, 52); \
    __m512i c4 = _mm512_srli_epi64(t4, 52); \
    t0 = _mm512_and_si512(t0, vmask52); t1 = _mm512_and_si512(t1, vmask52); \
    t2 = _mm512_and_si512(t2, vmask52); t3 = _mm512_and_si512(t3, vmask52); \
    t4 = _mm512_and_si512(t4, vmask52); \
    t4 = _mm512_add_epi64(t4, _mm512_alignr_epi64(c4, c3, 7)); \
    t3 = _mm512_add_epi64(t3, _mm512_alignr_epi64(c3, c2, 7)); \
    t2 = _mm512_add_epi64(t2, _mm512_alignr_epi64(c2, c1, 7)); \
    t1 = _mm512_add_epi64(t1, _mm512_alignr_epi64(c1, c0, 7)); \
    t0 = _mm512_add_epi64(t0, _mm512_alignr_epi64(c0, zero, 7)); \
    __m512i or_all = _mm512_or_si512(_mm512_or_si512(t0, t1), \
                                     _mm512_or_si512(_mm512_or_si512(t2, t3), t4)); \
    if (__builtin_expect(_mm512_test_epi64_mask(or_all, vnot52) != 0, 0)) { \
        do { \
            c0 = _mm512_srli_epi64(t0, 52); c1 = _mm512_srli_epi64(t1, 52); \
            c2 = _mm512_srli_epi64(t2, 52); c3 = _mm512_srli_epi64(t3, 52); \
            c4 = _mm512_srli_epi64(t4, 52); \
            t0 = _mm512_and_si512(t0, vmask52); t1 = _mm512_and_si512(t1, vmask52); \
            t2 = _mm512_and_si512(t2, vmask52); t3 = _mm512_and_si512(t3, vmask52); \
            t4 = _mm512_and_si512(t4, vmask52); \
            t4 = _mm512_add_epi64(t4, _mm512_alignr_epi64(c4, c3, 7)); \
            t3 = _mm512_add_epi64(t3, _mm512_alignr_epi64(c3, c2, 7)); \
            t2 = _mm512_add_epi64(t2, _mm512_alignr_epi64(c2, c1, 7)); \
            t1 = _mm512_add_epi64(t1, _mm512_alignr_epi64(c1, c0, 7)); \
            t0 = _mm512_add_epi64(t0, _mm512_alignr_epi64(c0, zero, 7)); \
            or_all = _mm512_or_si512(_mm512_or_si512(t0, t1), \
                                     _mm512_or_si512(_mm512_or_si512(t2, t3), t4)); \
        } while (_mm512_test_epi64_mask(or_all, vnot52)); \
    } \
} while (0)

__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_or_norm(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    __m512i idx0 = zero, idx1 = _mm512_set1_epi64(1);
    __m512i idx2 = _mm512_set1_epi64(2), idx3 = _mm512_set1_epi64(3);
    __m512i idx4 = _mm512_set1_epi64(4), idx5 = _mm512_set1_epi64(5);
    __m512i idx6 = _mm512_set1_epi64(6), idx7 = _mm512_set1_epi64(7);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        CIOS_PAIR(a0, idx0, idx1); CIOS_PAIR(a0, idx2, idx3);
        CIOS_PAIR(a0, idx4, idx5); CIOS_PAIR(a0, idx6, idx7);
        CIOS_PAIR(a1, idx0, idx1); CIOS_PAIR(a1, idx2, idx3);
        CIOS_PAIR(a1, idx4, idx5); CIOS_PAIR(a1, idx6, idx7);
        CIOS_PAIR(a2, idx0, idx1); CIOS_PAIR(a2, idx2, idx3);
        CIOS_PAIR(a2, idx4, idx5); CIOS_PAIR(a2, idx6, idx7);
        CIOS_PAIR(a3, idx0, idx1); CIOS_PAIR(a3, idx2, idx3);
        CIOS_PAIR(a3, idx4, idx5); CIOS_PAIR(a3, idx6, idx7);
        CIOS_PAIR(a4, idx0, idx1); CIOS_PAIR(a4, idx2, idx3);
        CIOS_PAIR(a4, idx4, idx5); CIOS_PAIR(a4, idx6, idx7);
        CARRY_NORM_FAST();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * Kernel 3: EVEX Memory Broadcast (set1 on L1 buffer, frees 8 ZMMs & Port 5)
 * ========================================================================= */
#define CIOS_MEM_STEP(i) do { \
    __m512i vai = _mm512_set1_epi64((long long)amem[i]); \
    t0 = _mm512_madd52lo_epu64(t0, vai, a0); \
    __m512i vm = _mm512_madd52lo_epu64(zero, t0, vinv); \
    t1 = _mm512_madd52lo_epu64(t1, vai, a1); \
    t2 = _mm512_madd52lo_epu64(t2, vai, a2); \
    t3 = _mm512_madd52lo_epu64(t3, vai, a3); \
    t4 = _mm512_madd52lo_epu64(t4, vai, a4); \
    vm = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vm)); \
    t0 = _mm512_madd52lo_epu64(t0, vm, n0); \
    __m512i vc = _mm512_maskz_srli_epi64(0x01, t0, 52); \
    t1 = _mm512_madd52lo_epu64(t1, vm, n1); \
    t2 = _mm512_madd52lo_epu64(t2, vm, n2); \
    t3 = _mm512_madd52lo_epu64(t3, vm, n3); \
    t4 = _mm512_madd52lo_epu64(t4, vm, n4); \
    t0 = _mm512_alignr_epi64(t1, t0, 1); \
    t0 = _mm512_add_epi64(t0, vc); \
    t0 = _mm512_madd52hi_epu64(t0, vai, a0); \
    t0 = _mm512_madd52hi_epu64(t0, vm, n0); \
    t1 = _mm512_alignr_epi64(t2, t1, 1); \
    t2 = _mm512_alignr_epi64(t3, t2, 1); \
    t3 = _mm512_alignr_epi64(t4, t3, 1); \
    t4 = _mm512_alignr_epi64(zero, t4, 1); \
    t1 = _mm512_madd52hi_epu64(t1, vai, a1); \
    t2 = _mm512_madd52hi_epu64(t2, vai, a2); \
    t3 = _mm512_madd52hi_epu64(t3, vai, a3); \
    t4 = _mm512_madd52hi_epu64(t4, vai, a4); \
    t1 = _mm512_madd52hi_epu64(t1, vm, n1); \
    t2 = _mm512_madd52hi_epu64(t2, vm, n2); \
    t3 = _mm512_madd52hi_epu64(t3, vm, n3); \
    t4 = _mm512_madd52hi_epu64(t4, vm, n4); \
} while (0)

__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_mem_bcast(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    uint64_t amem[40] __attribute__((aligned(64)));
    _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
    _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
    _mm512_store_si512(amem + 32, a4);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (int i = 0; i < 40; i++) CIOS_MEM_STEP(i);
        CARRY_NORM_FAST();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * Kernel 4: ifma_cios_mem_pair — 2x unrolled EVEX Memory Broadcast + or_norm
 * ========================================================================= */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_mem_pair(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    uint64_t amem[40] __attribute__((aligned(64)));
    _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
    _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
    _mm512_store_si512(amem + 32, a4);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (int i = 0; i < 40; i += 2) {
            CIOS_MEM_STEP(i);
            CIOS_MEM_STEP(i + 1);
        }
        CARRY_NORM_FAST();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * Kernel 5: Explicit EVEX {1to8} Inline Assembly CIOS (portable GCC/Clang)
 * Forces hardware {1to8} broadcast directly inside vpmadd52 instructions!
 * ========================================================================= */
__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_evex_1to8(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    uint64_t amem[40] __attribute__((aligned(64)));
    _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
    _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
    _mm512_store_si512(amem + 32, a4);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (int i = 0; i < 40; i++) {
            const uint64_t *ap = &amem[i];
            __asm__ (
                "vpmadd52luq (%[ap])%{1to8%}, %[a0], %[t0]\n\t"
                "vpmadd52luq (%[ap])%{1to8%}, %[a1], %[t1]\n\t"
                "vpmadd52luq (%[ap])%{1to8%}, %[a2], %[t2]\n\t"
                "vpmadd52luq (%[ap])%{1to8%}, %[a3], %[t3]\n\t"
                "vpmadd52luq (%[ap])%{1to8%}, %[a4], %[t4]\n\t"
                : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4)
                : [ap] "r"(ap), "m"(*ap), [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4)
            );
            __m512i vm = _mm512_madd52lo_epu64(zero, t0, vinv);
            vm = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vm));
            t0 = _mm512_madd52lo_epu64(t0, vm, n0);
            __m512i vc = _mm512_maskz_srli_epi64(0x01, t0, 52);
            t1 = _mm512_madd52lo_epu64(t1, vm, n1);
            t2 = _mm512_madd52lo_epu64(t2, vm, n2);
            t3 = _mm512_madd52lo_epu64(t3, vm, n3);
            t4 = _mm512_madd52lo_epu64(t4, vm, n4);
            t0 = _mm512_alignr_epi64(t1, t0, 1);
            t0 = _mm512_add_epi64(t0, vc);
            t1 = _mm512_alignr_epi64(t2, t1, 1);
            t2 = _mm512_alignr_epi64(t3, t2, 1);
            t3 = _mm512_alignr_epi64(t4, t3, 1);
            t4 = _mm512_alignr_epi64(zero, t4, 1);
            __asm__ (
                "vpmadd52huq (%[ap])%{1to8%}, %[a0], %[t0]\n\t"
                "vpmadd52huq (%[ap])%{1to8%}, %[a1], %[t1]\n\t"
                "vpmadd52huq (%[ap])%{1to8%}, %[a2], %[t2]\n\t"
                "vpmadd52huq (%[ap])%{1to8%}, %[a3], %[t3]\n\t"
                "vpmadd52huq (%[ap])%{1to8%}, %[a4], %[t4]\n\t"
                : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4)
                : [ap] "r"(ap), "m"(*ap), [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4)
            );
            t0 = _mm512_madd52hi_epu64(t0, vm, n0);
            t1 = _mm512_madd52hi_epu64(t1, vm, n1);
            t2 = _mm512_madd52hi_epu64(t2, vm, n2);
            t3 = _mm512_madd52hi_epu64(t3, vm, n3);
            t4 = _mm512_madd52hi_epu64(t4, vm, n4);
        }
        CARRY_NORM_FAST();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * Kernel 6: Unroll-8 EVEX {1to8} (eliminates 35/40 branches + base+disp8)
 * ========================================================================= */
#define EVEX_1TO8_STEP(disp) do { \
    __asm__ ( \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a0], %[t0]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a1], %[t1]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a2], %[t2]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a3], %[t3]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a4], %[t4]\n\t" \
        : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4) \
        : [amem] "r"(ap), "m"(*(const uint64_t (*)[8])ap), [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4) \
    ); \
    __m512i vm = _mm512_madd52lo_epu64(zero, t0, vinv); \
    vm = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vm)); \
    t0 = _mm512_madd52lo_epu64(t0, vm, n0); \
    __m512i vc = _mm512_maskz_srli_epi64(0x01, t0, 52); \
    t1 = _mm512_madd52lo_epu64(t1, vm, n1); \
    t2 = _mm512_madd52lo_epu64(t2, vm, n2); \
    t3 = _mm512_madd52lo_epu64(t3, vm, n3); \
    t4 = _mm512_madd52lo_epu64(t4, vm, n4); \
    t0 = _mm512_alignr_epi64(t1, t0, 1); \
    t0 = _mm512_add_epi64(t0, vc); \
    t1 = _mm512_alignr_epi64(t2, t1, 1); \
    t2 = _mm512_alignr_epi64(t3, t2, 1); \
    t3 = _mm512_alignr_epi64(t4, t3, 1); \
    t4 = _mm512_alignr_epi64(zero, t4, 1); \
    __asm__ ( \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a0], %[t0]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a1], %[t1]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a2], %[t2]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a3], %[t3]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a4], %[t4]\n\t" \
        : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4) \
        : [amem] "r"(ap), "m"(*(const uint64_t (*)[8])ap), [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4) \
    ); \
    t0 = _mm512_madd52hi_epu64(t0, vm, n0); \
    t1 = _mm512_madd52hi_epu64(t1, vm, n1); \
    t2 = _mm512_madd52hi_epu64(t2, vm, n2); \
    t3 = _mm512_madd52hi_epu64(t3, vm, n3); \
    t4 = _mm512_madd52hi_epu64(t4, vm, n4); \
} while (0)

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_evex_u8(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    uint64_t amem[40] __attribute__((aligned(64)));
    _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
    _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
    _mm512_store_si512(amem + 32, a4);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (int i = 0; i < 40; i += 8) {
            const uint64_t *ap = &amem[i];
            __asm__ volatile("" : : "m"(*(const uint64_t (*)[40])amem));
            EVEX_1TO8_STEP(0);
            EVEX_1TO8_STEP(8);
            EVEX_1TO8_STEP(16);
            EVEX_1TO8_STEP(24);
            EVEX_1TO8_STEP(32);
            EVEX_1TO8_STEP(40);
            EVEX_1TO8_STEP(48);
            EVEX_1TO8_STEP(56);
        }
        CARRY_NORM_FAST();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * Kernel 7: Unroll-8 EVEX {1to8} + Parallel s0 Scheduling (Zero Spills!)
 * ========================================================================= */
#define EVEX_1TO8_PIPE_STEP(disp) do { \
    __asm__ ( \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a0], %[t0]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a1], %[t1]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a2], %[t2]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a3], %[t3]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a4], %[t4]\n\t" \
        : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4) \
        : [amem] "r"(ap), "m"(*(const uint64_t (*)[8])ap), [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4) \
    ); \
    __m512i vm = _mm512_madd52lo_epu64(zero, t0, vinv); \
    vm = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vm)); \
    t0 = _mm512_madd52lo_epu64(t0, vm, n0); \
    __m512i vc = _mm512_maskz_srli_epi64(0x01, t0, 52); \
    t1 = _mm512_madd52lo_epu64(t1, vm, n1); \
    t2 = _mm512_madd52lo_epu64(t2, vm, n2); \
    t3 = _mm512_madd52lo_epu64(t3, vm, n3); \
    t4 = _mm512_madd52lo_epu64(t4, vm, n4); \
    __m512i s0 = _mm512_alignr_epi64(t1, t0, 1); \
    t1 = _mm512_alignr_epi64(t2, t1, 1); \
    t2 = _mm512_alignr_epi64(t3, t2, 1); \
    t3 = _mm512_alignr_epi64(t4, t3, 1); \
    t4 = _mm512_alignr_epi64(zero, t4, 1); \
    __asm__ ( \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a0], %[s0]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a1], %[t1]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a2], %[t2]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a3], %[t3]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a4], %[t4]\n\t" \
        : [s0] "+v"(s0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4) \
        : [amem] "r"(ap), "m"(*(const uint64_t (*)[8])ap), [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4) \
    ); \
    s0 = _mm512_madd52hi_epu64(s0, vm, n0); \
    t1 = _mm512_madd52hi_epu64(t1, vm, n1); \
    t2 = _mm512_madd52hi_epu64(t2, vm, n2); \
    t3 = _mm512_madd52hi_epu64(t3, vm, n3); \
    t4 = _mm512_madd52hi_epu64(t4, vm, n4); \
    t0 = _mm512_add_epi64(s0, vc); \
} while (0)

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_evex_u8_pipe(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    uint64_t amem[40] __attribute__((aligned(64)));
    _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
    _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
    _mm512_store_si512(amem + 32, a4);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (int i = 0; i < 40; i += 8) {
            const uint64_t *ap = &amem[i];
            __asm__ volatile("" : : "m"(*(const uint64_t (*)[40])amem));
            EVEX_1TO8_PIPE_STEP(0);
            EVEX_1TO8_PIPE_STEP(8);
            EVEX_1TO8_PIPE_STEP(16);
            EVEX_1TO8_PIPE_STEP(24);
            EVEX_1TO8_PIPE_STEP(32);
            EVEX_1TO8_PIPE_STEP(40);
            EVEX_1TO8_PIPE_STEP(48);
            EVEX_1TO8_PIPE_STEP(56);
        }
        CARRY_NORM_FAST();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* =========================================================================
 * General IFMA Multiplication (for 4-core & HT-safe Pippenger prover)
 * ========================================================================= */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_mul_one(uint64_t r[40], const uint64_t a[40], const uint64_t b[40],
                         const uint64_t N[48], uint64_t inv52) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i b0 = _mm512_loadu_si512(b + 0), b1 = _mm512_loadu_si512(b + 8);
    __m512i b2 = _mm512_loadu_si512(b + 16), b3 = _mm512_loadu_si512(b + 24);
    __m512i b4 = _mm512_loadu_si512(b + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i zero = _mm512_setzero_si512();
    __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;

    for (int i = 0; i < 40; i++) {
        __m512i vai = _mm512_set1_epi64((long long)a[i]);
        t0 = _mm512_madd52lo_epu64(t0, vai, b0);
        __m512i vm = _mm512_madd52lo_epu64(zero, t0, vinv);
        t1 = _mm512_madd52lo_epu64(t1, vai, b1);
        t2 = _mm512_madd52lo_epu64(t2, vai, b2);
        t3 = _mm512_madd52lo_epu64(t3, vai, b3);
        t4 = _mm512_madd52lo_epu64(t4, vai, b4);
        vm = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vm));
        t0 = _mm512_madd52lo_epu64(t0, vm, n0);
        __m512i vc = _mm512_maskz_srli_epi64(0x01, t0, 52);
        t1 = _mm512_madd52lo_epu64(t1, vm, n1);
        t2 = _mm512_madd52lo_epu64(t2, vm, n2);
        t3 = _mm512_madd52lo_epu64(t3, vm, n3);
        t4 = _mm512_madd52lo_epu64(t4, vm, n4);
        t0 = _mm512_alignr_epi64(t1, t0, 1);
        t0 = _mm512_add_epi64(t0, vc);
        t1 = _mm512_alignr_epi64(t2, t1, 1);
        t2 = _mm512_alignr_epi64(t3, t2, 1);
        t3 = _mm512_alignr_epi64(t4, t3, 1);
        t4 = _mm512_alignr_epi64(zero, t4, 1);
        t0 = _mm512_madd52hi_epu64(t0, vai, b0);
        t1 = _mm512_madd52hi_epu64(t1, vai, b1);
        t2 = _mm512_madd52hi_epu64(t2, vai, b2);
        t3 = _mm512_madd52hi_epu64(t3, vai, b3);
        t4 = _mm512_madd52hi_epu64(t4, vai, b4);
        t0 = _mm512_madd52hi_epu64(t0, vm, n0);
        t1 = _mm512_madd52hi_epu64(t1, vm, n1);
        t2 = _mm512_madd52hi_epu64(t2, vm, n2);
        t3 = _mm512_madd52hi_epu64(t3, vm, n3);
        t4 = _mm512_madd52hi_epu64(t4, vm, n4);
    }

    for (int p = 0; p < 2; p++) {
        __m512i c0 = _mm512_srli_epi64(t0, 52), c1 = _mm512_srli_epi64(t1, 52);
        __m512i c2 = _mm512_srli_epi64(t2, 52), c3 = _mm512_srli_epi64(t3, 52);
        __m512i c4 = _mm512_srli_epi64(t4, 52);
        t0 = _mm512_and_si512(t0, vmask52); t1 = _mm512_and_si512(t1, vmask52);
        t2 = _mm512_and_si512(t2, vmask52); t3 = _mm512_and_si512(t3, vmask52);
        t4 = _mm512_and_si512(t4, vmask52);
        t4 = _mm512_add_epi64(t4, _mm512_alignr_epi64(c4, c3, 7));
        t3 = _mm512_add_epi64(t3, _mm512_alignr_epi64(c3, c2, 7));
        t2 = _mm512_add_epi64(t2, _mm512_alignr_epi64(c2, c1, 7));
        t1 = _mm512_add_epi64(t1, _mm512_alignr_epi64(c1, c0, 7));
        t0 = _mm512_add_epi64(t0, _mm512_alignr_epi64(c0, zero, 7));
    }
    _mm512_storeu_si512(r + 0, t0); _mm512_storeu_si512(r + 8, t1);
    _mm512_storeu_si512(r + 16, t2); _mm512_storeu_si512(r + 24, t3);
    _mm512_storeu_si512(r + 32, t4);
}
#endif

static void get_cpu0_non_siblings(int *out_cpus, int *out_count, int *out_sibling) {
    *out_count = 0;
    *out_sibling = -1;
    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    int is_sib0[256] = {0};
    is_sib0[0] = 1;

    FILE *f = fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r");
    if (f) {
        char buf[128] = {0};
        if (fgets(buf, sizeof(buf), f)) {
            char *p = buf;
            while (*p) {
                while (*p && !isdigit((unsigned char)*p)) p++;
                if (!*p) break;
                int a = (int)strtol(p, &p, 10);
                int b = a;
                if (*p == '-') {
                    p++;
                    b = (int)strtol(p, &p, 10);
                }
                for (int c = a; c <= b && c < 256; c++) {
                    is_sib0[c] = 1;
                    if (c != 0) *out_sibling = c;
                }
            }
        }
        fclose(f);
    }
    for (int c = 0; c < ncpus && c < 256; c++) {
        if (!is_sib0[c]) out_cpus[(*out_count)++] = c;
    }
}

int main(int argc, char **argv) {
    const char *label = (argc >= 2) ? argv[1] : "default";
    char sN[MOD_HEX + 1], sx0[MOD_HEX + 1];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("genesis.json", "x0", sx0, sizeof(sx0))) {
        fprintf(stderr, "Missing genesis.json\n");
        return 1;
    }

    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *x0 = NULL, *ref_y = BN_new();
    BN_hex2bn(&N, sN);
    BN_hex2bn(&x0, sx0);

    BN_copy(ref_y, x0);
    run_openssl_sqr(ref_y, N, ctx, CHECK_STEPS);

    printf("=== Config: %s ===\n", label);

#if defined(__x86_64__)
    if (!__builtin_cpu_supports("avx512ifma")) {
        printf("No AVX-512 IFMA on this CPU\n");
        return 0;
    }

    cpu_set_t set0;
    CPU_ZERO(&set0);
    CPU_SET(0, &set0);
    sched_setaffinity(0, sizeof(set0), &set0);

    uint64_t N52[48] __attribute__((aligned(64))) = {0};
    uint64_t X52[48] __attribute__((aligned(64))) = {0};
    BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *y = BN_new();
    BN_set_bit(bnR52, 2080);
    BN_mod_inverse(bnR52inv, bnR52, N, ctx);
    BN_mod_mul(bnX52, x0, bnR52, N, ctx);
    bn_to_r52(N52, N);
    uint64_t inv52 = mont_inv64(N52[0]) & MASK52;

    #define BENCH_KERNEL(name, fn) do { \
        bn_to_r52(X52, bnX52); \
        fn(X52, N52, inv52, CHECK_STEPS); \
        r52_to_bn(y, X52); \
        BN_mod_mul(y, y, bnR52inv, N, ctx); \
        if (BN_cmp(y, ref_y) == 0) { \
            fn(X52, N52, inv52, 50000); \
            double t0 = now_sec(); \
            fn(X52, N52, inv52, BENCH_STEPS); \
            double dt = now_sec() - t0; \
            printf("  %-22s | PASS | %.3f M/s | %.2f ns/step\n", \
                   name, (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS); \
        } else { \
            printf("  %-22s | FAIL\n", name); \
        } \
    } while (0)

    BENCH_KERNEL("ifma_cios_curr", ifma_cios_curr);
    BENCH_KERNEL("ifma_cios_or_norm", ifma_cios_or_norm);
    BENCH_KERNEL("ifma_cios_mem_bcast", ifma_cios_mem_bcast);
    BENCH_KERNEL("ifma_cios_mem_pair", ifma_cios_mem_pair);
    BENCH_KERNEL("ifma_cios_evex_1to8", ifma_cios_evex_1to8);
    BENCH_KERNEL("ifma_cios_evex_u8", ifma_cios_evex_u8);
    BENCH_KERNEL("ifma_cios_evex_u8_pipe", ifma_cios_evex_u8_pipe);

    /* HT-Safe Rolling Concurrent Prover Benchmark */
    int non_sibs[256], n_non_sib = 0, sib0 = -1;
    get_cpu0_non_siblings(non_sibs, &n_non_sib, &sib0);
    if (n_non_sib > 0) {
        printf("  Topology: cpu0 | HT sibling: %d | Prover CPUs (%d):", sib0, n_non_sib);
        for (int i = 0; i < n_non_sib; i++) printf(" %d", non_sibs[i]);
        printf("\n");

        uint64_t a52_init[40] __attribute__((aligned(64))) = {0};
        bn_to_r52(X52, bnX52);
        memcpy(a52_init, X52, sizeof(a52_init));

        atomic_int stop_bg = 0;
        atomic_uint_fast64_t bg_muls = 0;
        double sqr_dt = 0.0;

        omp_set_num_threads(1 + n_non_sib);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            cpu_set_t cset;
            CPU_ZERO(&cset);
            if (tid == 0) CPU_SET(0, &cset);
            else CPU_SET(non_sibs[tid - 1], &cset);
            sched_setaffinity(0, sizeof(cset), &cset);
            #pragma omp barrier

            if (tid == 0) {
                ifma_cios_mem_bcast(X52, N52, inv52, 50000);
                double t0 = now_sec();
                ifma_cios_mem_bcast(X52, N52, inv52, BENCH_STEPS);
                sqr_dt = now_sec() - t0;
                atomic_store(&stop_bg, 1);
            } else {
                uint64_t ra[40] __attribute__((aligned(64)));
                uint64_t rb[40] __attribute__((aligned(64)));
                memcpy(ra, a52_init, sizeof(ra));
                memcpy(rb, a52_init, sizeof(rb));
                uint64_t local_ops = 0;
                while (!atomic_load_explicit(&stop_bg, memory_order_relaxed)) {
                    for (int k = 0; k < 256; k++) ifma_mul_one(ra, ra, rb, N52, inv52);
                    local_ops += 256;
                }
                atomic_fetch_add(&bg_muls, local_ops);
            }
        }
        double sqr_ms = (BENCH_STEPS / sqr_dt) / 1e6;
        double mul_ms = (atomic_load(&bg_muls) / sqr_dt) / 1e6;
        printf("  %-22s | Sqr(cpu0): %.3f M/s (%.2f ns) | BG Prover(core1): %.3f M/s\n",
               "ht_safe_concurrent", sqr_ms, 1000.0 / sqr_ms, mul_ms);
    }

    BN_free(bnR52); BN_free(bnR52inv); BN_free(bnX52); BN_free(y);
#endif

    BN_free(N); BN_free(x0); BN_free(ref_y);
    BN_CTX_free(ctx);
    return 0;
}
