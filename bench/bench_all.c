// Comprehensive VDF 2048-bit Modular Squaring & Prover Benchmark
#define _GNU_SOURCE
#include <omp.h>
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_GMP
#include <gmp.h>
extern mp_limb_t __gmpn_redc_1(mp_ptr, mp_ptr, mp_srcptr, mp_size_t, mp_limb_t);
extern mp_limb_t __gmpn_redc_2(mp_ptr, mp_ptr, mp_srcptr, mp_size_t, mp_srcptr);
#endif

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define MOD_BITS 2048
#define MOD_BYTES 256
#define MOD_HEX 512
#define LIMBS52 40
#define MASK52 0x000fffffffffffffULL
#define CHECK_STEPS 1000
#define BENCH_STEPS 1000000ULL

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

/* =========================================================================
 * 1. OpenSSL BN Montgomery Baseline
 * ========================================================================= */
static void run_openssl_mont(BIGNUM *y_mont, BN_MONT_CTX *mont, BN_CTX *ctx, uint64_t steps) {
    for (uint64_t i = 0; i < steps; i++) {
        BN_mod_mul_montgomery(y_mont, y_mont, y_mont, mont, ctx);
    }
}

static void run_openssl_sqr(BIGNUM *y, const BIGNUM *N, BN_CTX *ctx, uint64_t steps) {
    for (uint64_t i = 0; i < steps; i++) {
        BN_mod_sqr(y, y, N, ctx);
    }
}

/* =========================================================================
 * 2. GMP mpn_sqr + mpn_redc_2 (Hand-tuned x86_64 ADX/BMI2 assembly)
 * ========================================================================= */
#ifdef USE_GMP
static void bn_to_mpn(mp_limb_t *out, size_t limbs, const BIGNUM *bn) {
    memset(out, 0, limbs * sizeof(mp_limb_t));
    BN_bn2lebinpad(bn, (unsigned char *)out, (int)(limbs * sizeof(mp_limb_t)));
}

static void mpn_to_bn(BIGNUM *bn, const mp_limb_t *in, size_t limbs) {
    BN_lebin2bn((const unsigned char *)in, (int)(limbs * sizeof(mp_limb_t)), bn);
}

static void run_gmp_sqr_redc2(mp_limb_t *a, const mp_limb_t *np, const mp_limb_t *invm,
                              mp_size_t n, uint64_t steps) {
    mp_limb_t tp[64];
    for (uint64_t i = 0; i < steps; i++) {
        mpn_sqr(tp, a, n);
        mp_limb_t cy = __gmpn_redc_2(a, tp, np, n, invm);
        if (cy) mpn_sub_n(a, a, np, n);
    }
}

static void run_gmp_sqr_redc1(mp_limb_t *a, const mp_limb_t *np, mp_limb_t inv1,
                              mp_size_t n, uint64_t steps) {
    mp_limb_t tp[64];
    for (uint64_t i = 0; i < steps; i++) {
        mpn_sqr(tp, a, n);
        mp_limb_t cy = __gmpn_redc_1(a, tp, np, n, inv1);
        if (cy) mpn_sub_n(a, a, np, n);
    }
}
#endif

/* =========================================================================
 * 3. Custom x86_64 C/uint128 32x64-bit Montgomery CIOS (ADX/BMI2 compiled)
 * ========================================================================= */
static void run_u64_cios32(uint64_t a[32], const uint64_t N[32], uint64_t ninv0, uint64_t steps) {
    for (uint64_t s = 0; s < steps; s++) {
        uint64_t t[34] = {0};
        for (int i = 0; i < 32; i++) {
            uint64_t ai = a[i];
            uint64_t c = 0;
            for (int j = 0; j < 32; j++) {
                __uint128_t p = (__uint128_t)ai * a[j] + t[j] + c;
                t[j] = (uint64_t)p;
                c = (uint64_t)(p >> 64);
            }
            __uint128_t s1 = (__uint128_t)t[32] + c;
            t[32] = (uint64_t)s1;
            t[33] = (uint64_t)(s1 >> 64);

            uint64_t m = t[0] * ninv0;
            __uint128_t p0 = (__uint128_t)m * N[0] + t[0];
            c = (uint64_t)(p0 >> 64);
            for (int j = 1; j < 32; j++) {
                __uint128_t p = (__uint128_t)m * N[j] + t[j] + c;
                t[j - 1] = (uint64_t)p;
                c = (uint64_t)(p >> 64);
            }
            s1 = (__uint128_t)t[32] + c;
            t[31] = (uint64_t)s1;
            t[32] = t[33] + (uint64_t)(s1 >> 64);
            t[33] = 0;
        }
        int ge = (t[32] != 0);
        if (!ge) {
            for (int i = 31; i >= 0; i--) {
                if (t[i] != N[i]) { ge = (t[i] > N[i]); break; }
                if (i == 0) ge = 1;
            }
        }
        if (ge) {
            uint64_t bw = 0;
            for (int i = 0; i < 32; i++) {
                __uint128_t d = (__uint128_t)t[i] - N[i] - bw;
                a[i] = (uint64_t)d;
                bw = (d >> 127) & 1;
            }
        } else {
            memcpy(a, t, 32 * sizeof(uint64_t));
        }
    }
}

/* =========================================================================
 * 4. AVX-512 IFMA Kernels (x86_64)
 * ========================================================================= */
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

/* 4A. Current vdf.c CIOS kernel */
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

/* 4B. NEW: AVX-512 IFMA Separated Operand Scanning + 8-limb Block Montgomery
 * Breaks the 40-step serial dependency chain into 5 independent 8-limb blocks! */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static inline __m512i norm8(__m512i v, __m512i vmask52, __m512i zero) {
    __m512i c = _mm512_srli_epi64(v, 52);
    v = _mm512_and_si512(v, vmask52);
    v = _mm512_add_epi64(v, _mm512_alignr_epi64(c, zero, 7));
    c = _mm512_srli_epi64(v, 52);
    v = _mm512_and_si512(v, vmask52);
    v = _mm512_add_epi64(v, _mm512_alignr_epi64(c, zero, 7));
    return v;
}

__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_sos_block8(uint64_t a[48], const uint64_t N[48], const uint64_t Ninv8[8], uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);

    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);

    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    __m512i idx[8];
    for (int j = 0; j < 8; j++) idx[j] = _mm512_set1_epi64(j);

    __m512i vninv_base = _mm512_loadu_si512(Ninv8);
    __m512i vninv_sh[8];
    vninv_sh[0] = vninv_base;
    for (int j = 1; j < 8; j++) {
        vninv_sh[j] = _mm512_alignr_epi64(vninv_sh[j - 1], zero, 7);
    }

    for (uint64_t s = 0; s < steps; s++) {
        /* Phase 1: Schoolbook multiply P = a * a into P_lo[40] + t0..t4 (upper 40 limbs) */
        uint64_t P_lo[40] __attribute__((aligned(64)));
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;

        #define SQR_STEP(areg, k_idx, out_idx) do { \
            __m512i vai = _mm512_permutexvar_epi64(idx[k_idx], areg); \
            t0 = _mm512_madd52lo_epu64(t0, vai, a0); \
            t1 = _mm512_madd52lo_epu64(t1, vai, a1); \
            t2 = _mm512_madd52lo_epu64(t2, vai, a2); \
            t3 = _mm512_madd52lo_epu64(t3, vai, a3); \
            t4 = _mm512_madd52lo_epu64(t4, vai, a4); \
            P_lo[out_idx] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t0)); \
            t0 = _mm512_alignr_epi64(t1, t0, 1); \
            t1 = _mm512_alignr_epi64(t2, t1, 1); \
            t2 = _mm512_alignr_epi64(t3, t2, 1); \
            t3 = _mm512_alignr_epi64(t4, t3, 1); \
            t4 = _mm512_alignr_epi64(zero, t4, 1); \
            t0 = _mm512_madd52hi_epu64(t0, vai, a0); \
            t1 = _mm512_madd52hi_epu64(t1, vai, a1); \
            t2 = _mm512_madd52hi_epu64(t2, vai, a2); \
            t3 = _mm512_madd52hi_epu64(t3, vai, a3); \
            t4 = _mm512_madd52hi_epu64(t4, vai, a4); \
        } while (0)

        for (int k = 0; k < 8; k++) SQR_STEP(a0, k, k);
        for (int k = 0; k < 8; k++) SQR_STEP(a1, k, 8 + k);
        for (int k = 0; k < 8; k++) SQR_STEP(a2, k, 16 + k);
        for (int k = 0; k < 8; k++) SQR_STEP(a3, k, 24 + k);
        for (int k = 0; k < 8; k++) SQR_STEP(a4, k, 32 + k);
        #undef SQR_STEP

        __m512i p[10];
        p[0] = _mm512_load_si512(P_lo + 0);
        p[1] = _mm512_load_si512(P_lo + 8);
        p[2] = _mm512_load_si512(P_lo + 16);
        p[3] = _mm512_load_si512(P_lo + 24);
        p[4] = _mm512_load_si512(P_lo + 32);
        p[5] = t0; p[6] = t1; p[7] = t2; p[8] = t3; p[9] = t4;

        /* Phase 2: 5-step 8-limb Block Montgomery Reduction */
        __m512i carry_in = zero;
        for (int b = 0; b < 5; b++) {
            __m512i pb = _mm512_add_epi64(p[b], carry_in);
            /* Normalize pb to 52-bit limbs, propagating lane-7 overflow to p[b+1] */
            __m512i c = _mm512_srli_epi64(pb, 52);
            pb = _mm512_and_si512(pb, vmask52);
            p[b + 1] = _mm512_add_epi64(p[b + 1], _mm512_maskz_alignr_epi64(0x01, zero, c, 7));
            pb = _mm512_add_epi64(pb, _mm512_alignr_epi64(c, zero, 7));

            c = _mm512_srli_epi64(pb, 52);
            pb = _mm512_and_si512(pb, vmask52);
            p[b + 1] = _mm512_add_epi64(p[b + 1], _mm512_maskz_alignr_epi64(0x01, zero, c, 7));
            pb = _mm512_add_epi64(pb, _mm512_alignr_epi64(c, zero, 7));

            /* Compute M_b = (pb * Ninv8) mod 2^416 */
            __m512i mb = zero;
            for (int j = 0; j < 8; j++) {
                __m512i pj = _mm512_permutexvar_epi64(idx[j], pb);
                mb = _mm512_madd52lo_epu64(mb, pj, vninv_sh[j]);
                if (j < 7) mb = _mm512_madd52hi_epu64(mb, pj, vninv_sh[j + 1]);
            }
            mb = norm8(mb, vmask52, zero);

            /* Add M_b * N into (pb, p[b+1..b+5]) and shift right by 8 limbs */
            __m512i u0 = pb, u1 = p[b + 1], u2 = p[b + 2], u3 = p[b + 3], u4 = p[b + 4], u5 = p[b + 5];
            for (int j = 0; j < 8; j++) {
                __m512i mj = _mm512_permutexvar_epi64(idx[j], mb);
                u0 = _mm512_madd52lo_epu64(u0, mj, n0);
                __m512i vc = _mm512_maskz_srli_epi64(0x01, u0, 52);
                u1 = _mm512_madd52lo_epu64(u1, mj, n1);
                u2 = _mm512_madd52lo_epu64(u2, mj, n2);
                u3 = _mm512_madd52lo_epu64(u3, mj, n3);
                u4 = _mm512_madd52lo_epu64(u4, mj, n4);

                u0 = _mm512_alignr_epi64(u1, u0, 1);
                u0 = _mm512_add_epi64(u0, vc);
                u1 = _mm512_alignr_epi64(u2, u1, 1);
                u2 = _mm512_alignr_epi64(u3, u2, 1);
                u3 = _mm512_alignr_epi64(u4, u3, 1);
                u4 = _mm512_alignr_epi64(u5, u4, 1);
                u5 = _mm512_alignr_epi64(zero, u5, 1);

                u0 = _mm512_madd52hi_epu64(u0, mj, n0);
                u1 = _mm512_madd52hi_epu64(u1, mj, n1);
                u2 = _mm512_madd52hi_epu64(u2, mj, n2);
                u3 = _mm512_madd52hi_epu64(u3, mj, n3);
                u4 = _mm512_madd52hi_epu64(u4, mj, n4);
            }
            p[b + 1] = u0; p[b + 2] = u1; p[b + 3] = u2; p[b + 4] = u3; p[b + 5] = u4;
            carry_in = u5;
        }
        p[5] = _mm512_add_epi64(p[5], carry_in);

        /* Normalize p[5..9] to 52-bit limbs */
        t0 = p[5]; t1 = p[6]; t2 = p[7]; t3 = p[8]; t4 = p[9];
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

/* 4C. NEW: AVX-512 IFMA Squaring Symmetry (220 madd52 pairs instead of 400!) + 8-limb Block Montgomery */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_sym_block8(uint64_t a[48], const uint64_t N[48], const uint64_t Ninv8[8], uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);

    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);

    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    __m512i idx[8];
    for (int j = 0; j < 8; j++) idx[j] = _mm512_set1_epi64(j);

    __m512i vninv_base = _mm512_loadu_si512(Ninv8);
    __m512i vninv_sh[8];
    vninv_sh[0] = vninv_base;
    for (int j = 1; j < 8; j++) {
        vninv_sh[j] = _mm512_alignr_epi64(vninv_sh[j - 1], zero, 7);
    }

    for (uint64_t s = 0; s < steps; s++) {
        /* Doubled inputs for off-diagonal terms (2*a < 2^53,Wait: vpmadd52 uses low 52 bits!
           So we CANNOT double `a` before vpmadd52! Instead, we double the ACCUMULATED off-diagonal products
           or use `a_i * a_j` twice! Actually, let's check:
           Accumulating off-diagonal `a_i * a_j` (i < j) in `t0..t4` and doubling at the end works ONLY if
           we separate diagonal `a_i * a_i`! Let's do off-diagonal into `p_off` and diagonal into `p_diag`?
           Even simpler: for 8-limb chunks A_b, within chunk A_b vs A_c (b < c), all 64 products are off-diagonal,
           and for b == c, we just mask! Let's do:
           For b = 0..4, k = 0..7:
           - `2 * a[b*8+k]`? No, `2*a` can be 53 bits.
           - Instead, compute `off` using `mask` for upper-triangle, double `off` once, then add 40 diagonal `a[i]*a[i]`! */
        uint64_t P_lo[40] __attribute__((aligned(64)));
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;

        /* Chunk 0 (k=0..7): mask off lanes <= k in a0 */
        for (int k = 0; k < 8; k++) {
            __m512i vai = _mm512_permutexvar_epi64(idx[k], a0);
            __mmask8 m0 = (__mmask8)(0xFF << (k + 1));
            t0 = _mm512_mask_madd52lo_epu64(t0, m0, vai, a0);
            t1 = _mm512_madd52lo_epu64(t1, vai, a1);
            t2 = _mm512_madd52lo_epu64(t2, vai, a2);
            t3 = _mm512_madd52lo_epu64(t3, vai, a3);
            t4 = _mm512_madd52lo_epu64(t4, vai, a4);
            P_lo[k] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t0));
            t0 = _mm512_alignr_epi64(t1, t0, 1);
            t1 = _mm512_alignr_epi64(t2, t1, 1);
            t2 = _mm512_alignr_epi64(t3, t2, 1);
            t3 = _mm512_alignr_epi64(t4, t3, 1);
            t4 = _mm512_alignr_epi64(zero, t4, 1);
            t0 = _mm512_mask_madd52hi_epu64(t0, m0, vai, a0);
            t1 = _mm512_madd52hi_epu64(t1, vai, a1);
            t2 = _mm512_madd52hi_epu64(t2, vai, a2);
            t3 = _mm512_madd52hi_epu64(t3, vai, a3);
            t4 = _mm512_madd52hi_epu64(t4, vai, a4);
        }
        /* Chunk 1 (k=0..7): only a1..a4! */
        for (int k = 0; k < 8; k++) {
            __m512i vai = _mm512_permutexvar_epi64(idx[k], a1);
            __mmask8 m1 = (__mmask8)(0xFF << (k + 1));
            t1 = _mm512_mask_madd52lo_epu64(t1, m1, vai, a1);
            t2 = _mm512_madd52lo_epu64(t2, vai, a2);
            t3 = _mm512_madd52lo_epu64(t3, vai, a3);
            t4 = _mm512_madd52lo_epu64(t4, vai, a4);
            P_lo[8 + k] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t0));
            t0 = _mm512_alignr_epi64(t1, t0, 1);
            t1 = _mm512_alignr_epi64(t2, t1, 1);
            t2 = _mm512_alignr_epi64(t3, t2, 1);
            t3 = _mm512_alignr_epi64(t4, t3, 1);
            t4 = _mm512_alignr_epi64(zero, t4, 1);
            t1 = _mm512_mask_madd52hi_epu64(t1, m1, vai, a1);
            t2 = _mm512_madd52hi_epu64(t2, vai, a2);
            t3 = _mm512_madd52hi_epu64(t3, vai, a3);
            t4 = _mm512_madd52hi_epu64(t4, vai, a4);
        }
        /* Wait: for Chunk 1..4, t0 was ALREADY shifted by 8 lanes, so a1*a1 starts at lane 8+8=16,
           which is t1! Wait: at k=0 of Chunk 1 (total step 8), t0 has shifted 8 times, so t0 holds limbs 8..15,
           and t1 holds limbs 16..23! That matches a1 (limbs 8..15) * a1 (limbs 8..15) -> limb 16 = t1[0]!
           AND after alignr, t1 shifted to t0? NO! At k=0, before alignr, t1[0] is limb 16.
           After alignr, limb 16 moves to t0[7], so hi goes to t0[7] (which is t1 before alignr? No, t0[7] IS limb 15+1? Wait:
           before alignr: t0 = [8..15], t1 = [16..23].
           At step 8+k: we compute a[8+k] * a[8..39], which contributes to limbs 16+k .. 47+k!
           In particular, a[8+k] * a1 contributes to limbs 16+k .. 23+k, which is t1 BEFORE alignr!
           After alignr by 1, limb 16+k moved into t0[7] (wait: t0[0] was saved as P_lo[8+k], and t1[0] moved to t0[7]!),
           so `hi` (limb 17+k) is in `t1[0]` AFTER alignr! YES! Because t1[0] after alignr was t1[1] before alignr = limb 17+k!
           Let's verify:
           Before alignr: t1[j] = limb (16 + k + j).
           `lo` of a[8+k]*a[8+j] goes to limb (16+k+j) = t1[j].
           After alignr: t1'[j] = t1[j+1] = limb (17 + k + j).
           `hi` of a[8+k]*a[8+j] goes to limb (17+k+j) = t1'[j]!
           WAIT: what about `t0`? In Chunk 1, `m1` has bit `0`..`k` = 0, so `lo` at `j=0..k` is 0, and `hi` at `j=7` goes to `t1'[7]` (limb 24+k), while `t1'[0..6]` = `t1[1..7]`.
           Wait: `t1` shifted into `t0` at `t0'[7]`, and `t1'[7]` came from `t2[0]`! So `madd52hi` on `t1'` STILL hits the exact right limbs `17+k .. 24+k`! */
        /* Chunk 2 (k=0..7): only a2..a4 */
        for (int k = 0; k < 8; k++) {
            __m512i vai = _mm512_permutexvar_epi64(idx[k], a2);
            __mmask8 m2 = (__mmask8)(0xFF << (k + 1));
            t2 = _mm512_mask_madd52lo_epu64(t2, m2, vai, a2);
            t3 = _mm512_madd52lo_epu64(t3, vai, a3);
            t4 = _mm512_madd52lo_epu64(t4, vai, a4);
            P_lo[16 + k] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t0));
            t0 = _mm512_alignr_epi64(t1, t0, 1);
            t1 = _mm512_alignr_epi64(t2, t1, 1);
            t2 = _mm512_alignr_epi64(t3, t2, 1);
            t3 = _mm512_alignr_epi64(t4, t3, 1);
            t4 = _mm512_alignr_epi64(zero, t4, 1);
            t2 = _mm512_mask_madd52hi_epu64(t2, m2, vai, a2);
            t3 = _mm512_madd52hi_epu64(t3, vai, a3);
            t4 = _mm512_madd52hi_epu64(t4, vai, a4);
        }
        /* Chunk 3 (k=0..7): only a3..a4 */
        for (int k = 0; k < 8; k++) {
            __m512i vai = _mm512_permutexvar_epi64(idx[k], a3);
            __mmask8 m3 = (__mmask8)(0xFF << (k + 1));
            t3 = _mm512_mask_madd52lo_epu64(t3, m3, vai, a3);
            t4 = _mm512_madd52lo_epu64(t4, vai, a4);
            P_lo[24 + k] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t0));
            t0 = _mm512_alignr_epi64(t1, t0, 1);
            t1 = _mm512_alignr_epi64(t2, t1, 1);
            t2 = _mm512_alignr_epi64(t3, t2, 1);
            t3 = _mm512_alignr_epi64(t4, t3, 1);
            t4 = _mm512_alignr_epi64(zero, t4, 1);
            t3 = _mm512_mask_madd52hi_epu64(t3, m3, vai, a3);
            t4 = _mm512_madd52hi_epu64(t4, vai, a4);
        }
        /* Chunk 4 (k=0..7): only a4 */
        for (int k = 0; k < 8; k++) {
            __m512i vai = _mm512_permutexvar_epi64(idx[k], a4);
            __mmask8 m4 = (__mmask8)(0xFF << (k + 1));
            t4 = _mm512_mask_madd52lo_epu64(t4, m4, vai, a4);
            P_lo[32 + k] = (uint64_t)_mm_cvtsi128_si64(_mm512_castsi512_si128(t0));
            t0 = _mm512_alignr_epi64(t1, t0, 1);
            t1 = _mm512_alignr_epi64(t2, t1, 1);
            t2 = _mm512_alignr_epi64(t3, t2, 1);
            t3 = _mm512_alignr_epi64(t4, t3, 1);
            t4 = _mm512_alignr_epi64(zero, t4, 1);
            t4 = _mm512_mask_madd52hi_epu64(t4, m4, vai, a4);
        }

        __m512i p[10];
        /* Double all off-diagonal accumulators */
        p[0] = _mm512_slli_epi64(_mm512_load_si512(P_lo + 0), 1);
        p[1] = _mm512_slli_epi64(_mm512_load_si512(P_lo + 8), 1);
        p[2] = _mm512_slli_epi64(_mm512_load_si512(P_lo + 16), 1);
        p[3] = _mm512_slli_epi64(_mm512_load_si512(P_lo + 24), 1);
        p[4] = _mm512_slli_epi64(_mm512_load_si512(P_lo + 32), 1);
        p[5] = _mm512_slli_epi64(t0, 1);
        p[6] = _mm512_slli_epi64(t1, 1);
        p[7] = _mm512_slli_epi64(t2, 1);
        p[8] = _mm512_slli_epi64(t3, 1);
        p[9] = _mm512_slli_epi64(t4, 1);

        /* Add diagonal squares a[i]*a[i] at limb 2*i (lo) and 2*i+1 (hi) */
        __m512i av[5] = {a0, a1, a2, a3, a4};
        __m512i idx_even = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);
        __m512i idx_odd  = _mm512_set_epi64(7, 7, 6, 6, 5, 5, 4, 4);
        for (int b = 0; b < 5; b++) {
            __m512i dlo = _mm512_madd52lo_epu64(zero, av[b], av[b]);
            __m512i dhi = _mm512_madd52hi_epu64(zero, av[b], av[b]);
            /* Interleave dlo and dhi: even lanes get dlo, odd lanes get dhi */
            __m512i d0 = _mm512_mask_blend_epi64(0xAA,
                            _mm512_permutexvar_epi64(idx_even, dlo),
                            _mm512_permutexvar_epi64(idx_even, dhi));
            __m512i d1 = _mm512_mask_blend_epi64(0xAA,
                            _mm512_permutexvar_epi64(idx_odd, dlo),
                            _mm512_permutexvar_epi64(idx_odd, dhi));
            p[2 * b]     = _mm512_add_epi64(p[2 * b], d0);
            p[2 * b + 1] = _mm512_add_epi64(p[2 * b + 1], d1);
        }

        /* Phase 2: 5-step 8-limb Block Montgomery Reduction */
        __m512i carry_in = zero;
        for (int b = 0; b < 5; b++) {
            __m512i pb = _mm512_add_epi64(p[b], carry_in);
            __m512i c = _mm512_srli_epi64(pb, 52);
            pb = _mm512_and_si512(pb, vmask52);
            p[b + 1] = _mm512_add_epi64(p[b + 1], _mm512_maskz_alignr_epi64(0x01, zero, c, 7));
            pb = _mm512_add_epi64(pb, _mm512_alignr_epi64(c, zero, 7));

            c = _mm512_srli_epi64(pb, 52);
            pb = _mm512_and_si512(pb, vmask52);
            p[b + 1] = _mm512_add_epi64(p[b + 1], _mm512_maskz_alignr_epi64(0x01, zero, c, 7));
            pb = _mm512_add_epi64(pb, _mm512_alignr_epi64(c, zero, 7));

            __m512i mb = zero;
            for (int j = 0; j < 8; j++) {
                __m512i pj = _mm512_permutexvar_epi64(idx[j], pb);
                mb = _mm512_madd52lo_epu64(mb, pj, vninv_sh[j]);
                if (j < 7) mb = _mm512_madd52hi_epu64(mb, pj, vninv_sh[j + 1]);
            }
            mb = norm8(mb, vmask52, zero);

            __m512i u0 = pb, u1 = p[b + 1], u2 = p[b + 2], u3 = p[b + 3], u4 = p[b + 4], u5 = p[b + 5];
            for (int j = 0; j < 8; j++) {
                __m512i mj = _mm512_permutexvar_epi64(idx[j], mb);
                u0 = _mm512_madd52lo_epu64(u0, mj, n0);
                __m512i vc = _mm512_maskz_srli_epi64(0x01, u0, 52);
                u1 = _mm512_madd52lo_epu64(u1, mj, n1);
                u2 = _mm512_madd52lo_epu64(u2, mj, n2);
                u3 = _mm512_madd52lo_epu64(u3, mj, n3);
                u4 = _mm512_madd52lo_epu64(u4, mj, n4);

                u0 = _mm512_alignr_epi64(u1, u0, 1);
                u0 = _mm512_add_epi64(u0, vc);
                u1 = _mm512_alignr_epi64(u2, u1, 1);
                u2 = _mm512_alignr_epi64(u3, u2, 1);
                u3 = _mm512_alignr_epi64(u4, u3, 1);
                u4 = _mm512_alignr_epi64(u5, u4, 1);
                u5 = _mm512_alignr_epi64(zero, u5, 1);

                u0 = _mm512_madd52hi_epu64(u0, mj, n0);
                u1 = _mm512_madd52hi_epu64(u1, mj, n1);
                u2 = _mm512_madd52hi_epu64(u2, mj, n2);
                u3 = _mm512_madd52hi_epu64(u3, mj, n3);
                u4 = _mm512_madd52hi_epu64(u4, mj, n4);
            }
            p[b + 1] = u0; p[b + 2] = u1; p[b + 3] = u2; p[b + 4] = u3; p[b + 5] = u4;
            carry_in = u5;
        }
        p[5] = _mm512_add_epi64(p[5], carry_in);

        t0 = p[5]; t1 = p[6]; t2 = p[7]; t3 = p[8]; t4 = p[9];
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

/* 4D. NEW: Critical-Path-Optimized AVX-512 IFMA CIOS
 * Schedules alignr + madd52hi(a) + madd52hi(n) in parallel with vc0 computation,
 * removing 8 cycles of serial latency per limb (320 cycles/step)! */
#define CIOS_FAST_STEP(areg, idx_k) do { \
    __m512i vai = _mm512_permutexvar_epi64(idx_k, areg); \
    __m512i t0_a = _mm512_madd52lo_epu64(t0, vai, a0); \
    __m512i vm = _mm512_madd52lo_epu64(zero, t0_a, vinv); \
    t1 = _mm512_madd52lo_epu64(t1, vai, a1); \
    t2 = _mm512_madd52lo_epu64(t2, vai, a2); \
    t3 = _mm512_madd52lo_epu64(t3, vai, a3); \
    t4 = _mm512_madd52lo_epu64(t4, vai, a4); \
    vm = _mm512_permutexvar_epi64(zero, vm); \
    __m512i t0_n = _mm512_madd52lo_epu64(t0_a, vm, n0); \
    __m512i vc = _mm512_maskz_srli_epi64(0x01, t0_n, 52); \
    t1 = _mm512_madd52lo_epu64(t1, vm, n1); \
    t2 = _mm512_madd52lo_epu64(t2, vm, n2); \
    t3 = _mm512_madd52lo_epu64(t3, vm, n3); \
    t4 = _mm512_madd52lo_epu64(t4, vm, n4); \
    __m512i s0 = _mm512_alignr_epi64(t1, t0_n, 1); \
    t1 = _mm512_alignr_epi64(t2, t1, 1); \
    t2 = _mm512_alignr_epi64(t3, t2, 1); \
    t3 = _mm512_alignr_epi64(t4, t3, 1); \
    t4 = _mm512_alignr_epi64(zero, t4, 1); \
    s0 = _mm512_madd52hi_epu64(s0, vai, a0); \
    s0 = _mm512_madd52hi_epu64(s0, vm, n0); \
    t1 = _mm512_madd52hi_epu64(t1, vai, a1); \
    t2 = _mm512_madd52hi_epu64(t2, vai, a2); \
    t3 = _mm512_madd52hi_epu64(t3, vai, a3); \
    t4 = _mm512_madd52hi_epu64(t4, vai, a4); \
    t1 = _mm512_madd52hi_epu64(t1, vm, n1); \
    t2 = _mm512_madd52hi_epu64(t2, vm, n2); \
    t3 = _mm512_madd52hi_epu64(t3, vm, n3); \
    t4 = _mm512_madd52hi_epu64(t4, vm, n4); \
    t0 = _mm512_add_epi64(s0, vc); \
} while (0)

__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_fast(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
    __m512i idx[8];
    for (int j = 0; j < 8; j++) idx[j] = _mm512_set1_epi64(j);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        for (int k = 0; k < 8; k++) CIOS_FAST_STEP(a0, idx[k]);
        for (int k = 0; k < 8; k++) CIOS_FAST_STEP(a1, idx[k]);
        for (int k = 0; k < 8; k++) CIOS_FAST_STEP(a2, idx[k]);
        for (int k = 0; k < 8; k++) CIOS_FAST_STEP(a3, idx[k]);
        for (int k = 0; k < 8; k++) CIOS_FAST_STEP(a4, idx[k]);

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

/* 4E. Fixed 2-pass carry + unrolled CIOS_PAIR (no loop branch in carry norm) */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_noloop(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i a0 = _mm512_load_si512(a + 0), a1 = _mm512_load_si512(a + 8);
    __m512i a2 = _mm512_load_si512(a + 16), a3 = _mm512_load_si512(a + 24);
    __m512i a4 = _mm512_load_si512(a + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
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

        /* Pass 1 */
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
        /* Pass 2 */
        c0 = _mm512_srli_epi64(t0, 52); c1 = _mm512_srli_epi64(t1, 52);
        c2 = _mm512_srli_epi64(t2, 52); c3 = _mm512_srli_epi64(t3, 52);
        c4 = _mm512_srli_epi64(t4, 52);
        t0 = _mm512_and_si512(t0, vmask52); t1 = _mm512_and_si512(t1, vmask52);
        t2 = _mm512_and_si512(t2, vmask52); t3 = _mm512_and_si512(t3, vmask52);
        t4 = _mm512_and_si512(t4, vmask52);
        t4 = _mm512_add_epi64(t4, _mm512_alignr_epi64(c4, c3, 7));
        t3 = _mm512_add_epi64(t3, _mm512_alignr_epi64(c3, c2, 7));
        t2 = _mm512_add_epi64(t2, _mm512_alignr_epi64(c2, c1, 7));
        t1 = _mm512_add_epi64(t1, _mm512_alignr_epi64(c1, c0, 7));
        t0 = _mm512_add_epi64(t0, _mm512_alignr_epi64(c0, zero, 7));

        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* 4F. General AVX-512 IFMA 40x52-bit Montgomery Multiplication: r = a * b * R^-1 mod N */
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
        vm = _mm512_permutexvar_epi64(zero, vm);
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

    BN_MONT_CTX *mont = BN_MONT_CTX_new();
    BN_MONT_CTX_set(mont, N, ctx);

    printf("=== Compiler/Config: %s ===\n", label);

    /* 1. OpenSSL BN Montgomery */
    {
        BIGNUM *y = BN_dup(x0), *ym = BN_new();
        BN_to_montgomery(ym, y, mont, ctx);
        run_openssl_mont(ym, mont, ctx, CHECK_STEPS);
        BN_from_montgomery(y, ym, mont, ctx);
        int ok = (BN_cmp(y, ref_y) == 0);
        if (ok) {
            double t0 = now_sec();
            run_openssl_mont(ym, mont, ctx, BENCH_STEPS / 4);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "openssl_bn_mont", (BENCH_STEPS / 4 / dt) / 1e6, dt * 1e9 / (BENCH_STEPS / 4));
        } else {
            printf("  %-24s | FAIL\n", "openssl_bn_mont");
        }
        BN_free(y); BN_free(ym);
    }

#ifdef USE_GMP
    /* 2. GMP mpn_sqr + mpn_redc_2 & mpn_redc_1 */
    {
        const mp_size_t n = 32;
        mp_limb_t np[32], a[32], invm[2] = {0};
        bn_to_mpn(np, n, N);

        BIGNUM *B128 = BN_new();
        BN_set_bit(B128, 128);
        BIGNUM *ninv128 = BN_mod_inverse(NULL, N, B128, ctx);
        BN_sub(ninv128, B128, ninv128);
        bn_to_mpn(invm, 2, ninv128);
        BN_free(B128); BN_free(ninv128);

        BIGNUM *ym = BN_new(), *y = BN_new();
        BN_to_montgomery(ym, x0, mont, ctx);
        bn_to_mpn(a, n, ym);
        run_gmp_sqr_redc2(a, np, invm, n, CHECK_STEPS);
        mpn_to_bn(ym, a, n);
        BN_from_montgomery(y, ym, mont, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            run_gmp_sqr_redc2(a, np, invm, n, 10000);
            double t0 = now_sec();
            run_gmp_sqr_redc2(a, np, invm, n, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "gmp_redc2", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "gmp_redc2");
        }

        BN_to_montgomery(ym, x0, mont, ctx);
        bn_to_mpn(a, n, ym);
        run_gmp_sqr_redc1(a, np, invm[0], n, CHECK_STEPS);
        mpn_to_bn(ym, a, n);
        BN_from_montgomery(y, ym, mont, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            run_gmp_sqr_redc1(a, np, invm[0], n, 10000);
            double t0 = now_sec();
            run_gmp_sqr_redc1(a, np, invm[0], n, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "gmp_redc1", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "gmp_redc1");
        }
        BN_free(ym); BN_free(y);
    }
#endif

    /* 3. C uint128 32x64-bit CIOS */
    {
        uint64_t N64[32] = {0}, A64[32] = {0};
        BN_bn2lebinpad(N, (unsigned char *)N64, 256);
        uint64_t ninv0 = mont_inv64(N64[0]);
        BIGNUM *ym = BN_new(), *y = BN_new();
        BN_to_montgomery(ym, x0, mont, ctx);
        BN_bn2lebinpad(ym, (unsigned char *)A64, 256);
        run_u64_cios32(A64, N64, ninv0, CHECK_STEPS);
        BN_lebin2bn((unsigned char *)A64, 256, ym);
        BN_from_montgomery(y, ym, mont, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            run_u64_cios32(A64, N64, ninv0, 10000);
            double t0 = now_sec();
            run_u64_cios32(A64, N64, ninv0, BENCH_STEPS / 2);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "u64_cios32", (BENCH_STEPS / 2 / dt) / 1e6, dt * 1e9 / (BENCH_STEPS / 2));
        } else {
            printf("  %-24s | FAIL\n", "u64_cios32");
        }
        BN_free(ym); BN_free(y);
    }

#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx512ifma")) {
        uint64_t N52[48] __attribute__((aligned(64))) = {0};
        uint64_t X52[48] __attribute__((aligned(64))) = {0};
        BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *y = BN_new();
        BN_set_bit(bnR52, 2080);
        BN_mod_inverse(bnR52inv, bnR52, N, ctx);
        BN_mod_mul(bnX52, x0, bnR52, N, ctx);
        bn_to_r52(N52, N);
        uint64_t inv52 = mont_inv64(N52[0]) & MASK52;

        BIGNUM *B416 = BN_new();
        BN_set_bit(B416, 416);
        BIGNUM *ninv416 = BN_mod_inverse(NULL, N, B416, ctx);
        BN_sub(ninv416, B416, ninv416);
        uint64_t Ninv8_pad[48] = {0};
        bn_to_r52(Ninv8_pad, ninv416);
        uint64_t Ninv8[8] __attribute__((aligned(64)));
        memcpy(Ninv8, Ninv8_pad, sizeof(Ninv8));
        BN_free(B416); BN_free(ninv416);

        /* 4A. ifma_cios_curr */
        bn_to_r52(X52, bnX52);
        ifma_cios_curr(X52, N52, inv52, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            ifma_cios_curr(X52, N52, inv52, 10000);
            double t0 = now_sec();
            ifma_cios_curr(X52, N52, inv52, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "ifma_cios_curr", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "ifma_cios_curr");
        }

        /* 4B. ifma_sos_block8 */
        bn_to_r52(X52, bnX52);
        ifma_sos_block8(X52, N52, Ninv8, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            ifma_sos_block8(X52, N52, Ninv8, 10000);
            double t0 = now_sec();
            ifma_sos_block8(X52, N52, Ninv8, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "ifma_sos_block8", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "ifma_sos_block8");
        }

        /* 4C. ifma_sym_block8 */
        bn_to_r52(X52, bnX52);
        ifma_sym_block8(X52, N52, Ninv8, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            ifma_sym_block8(X52, N52, Ninv8, 10000);
            double t0 = now_sec();
            ifma_sym_block8(X52, N52, Ninv8, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "ifma_sym_block8", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "ifma_sym_block8");
        }

        /* 4D. ifma_cios_fast */
        bn_to_r52(X52, bnX52);
        ifma_cios_fast(X52, N52, inv52, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            ifma_cios_fast(X52, N52, inv52, 10000);
            double t0 = now_sec();
            ifma_cios_fast(X52, N52, inv52, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "ifma_cios_fast", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "ifma_cios_fast");
        }

        /* 4E. ifma_cios_noloop */
        bn_to_r52(X52, bnX52);
        ifma_cios_noloop(X52, N52, inv52, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        if (BN_cmp(y, ref_y) == 0) {
            ifma_cios_noloop(X52, N52, inv52, 10000);
            double t0 = now_sec();
            ifma_cios_noloop(X52, N52, inv52, BENCH_STEPS);
            double dt = now_sec() - t0;
            printf("  %-24s | PASS | %.3f M/s | %.1f ns/step\n",
                   "ifma_cios_noloop", (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS);
        } else {
            printf("  %-24s | FAIL\n", "ifma_cios_noloop");
        }

        /* 5. Prover Mul Throughput (4-core OpenMP): OpenSSL BN_MONT vs IFMA_MUL */
        {
            uint64_t mul_ops = 500000ULL;
            double tp0 = now_sec();
            #pragma omp parallel
            {
                BN_CTX *pctx = BN_CTX_new();
                BIGNUM *ma = BN_dup(x0), *mb = BN_dup(x0);
                BN_to_montgomery(ma, ma, mont, pctx);
                BN_to_montgomery(mb, mb, mont, pctx);
                #pragma omp for schedule(static)
                for (uint64_t i = 0; i < mul_ops; i++) {
                    BN_mod_mul_montgomery(ma, ma, mb, mont, pctx);
                }
                BN_free(ma); BN_free(mb); BN_CTX_free(pctx);
            }
            double dt_bn = now_sec() - tp0;

            uint64_t a52_0[40] __attribute__((aligned(64))) = {0};
            memcpy(a52_0, X52, sizeof(a52_0));
            double tp1 = now_sec();
            #pragma omp parallel
            {
                uint64_t ra[40] __attribute__((aligned(64)));
                uint64_t rb[40] __attribute__((aligned(64)));
                memcpy(ra, a52_0, sizeof(ra));
                memcpy(rb, a52_0, sizeof(rb));
                #pragma omp for schedule(static)
                for (uint64_t i = 0; i < mul_ops; i++) {
                    ifma_mul_one(ra, ra, rb, N52, inv52);
                }
            }
            double dt_ifma = now_sec() - tp1;
            printf("  %-24s | 4-core BN_MONT: %.3f M/s | 4-core IFMA_MUL: %.3f M/s (%.2fx)\n",
                   "prover_mul_4core", (mul_ops / dt_bn) / 1e6, (mul_ops / dt_ifma) / 1e6, dt_bn / dt_ifma);
        }

        BN_free(bnR52); BN_free(bnR52inv); BN_free(bnX52); BN_free(y);
    }
#endif

    BN_MONT_CTX_free(mont);
    BN_free(N); BN_free(x0); BN_free(ref_y);
    BN_CTX_free(ctx);
    return 0;
}
