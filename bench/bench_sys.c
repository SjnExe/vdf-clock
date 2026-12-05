// Full End-to-End Prover + u40_pipe + OS Isolation / Hugepages Benchmark
#define _GNU_SOURCE
#include <omp.h>
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define MOD_BITS 2048
#define MOD_BYTES 256
#define MOD_HEX 512
#define BLOCK_SIZE 32768ULL
#define LIMBS52 40
#define MASK52 0x000fffffffffffffULL
#define CHECK_STEPS 2000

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

static void *xalloc_aligned(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) { perror("posix_memalign"); exit(1); }
    return p;
}

static void bn_to_hex512(char out[MOD_HEX + 1], const BIGNUM *bn) {
    char *raw = BN_bn2hex(bn);
    size_t len = strlen(raw);
    memset(out, '0', MOD_HEX);
    if (len <= MOD_HEX) memcpy(out + (MOD_HEX - len), raw, len);
    else memcpy(out, raw + (len - MOD_HEX), MOD_HEX);
    for (int i = 0; i < MOD_HEX; i++) if (out[i] >= 'A' && out[i] <= 'F') out[i] += 32;
    out[MOD_HEX] = 0;
    OPENSSL_free(raw);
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
    while (*p && *p != '"' && *p != ',' && *p != '\n' && *p != '}' && i + 1 < max) out[i++] = *p++;
    out[i] = 0;
    free(buf);
    return 1;
}

static void derive_challenge_prime(BIGNUM *l, const char *sN, const char *sx,
                                   const char *sy, uint64_t T, BN_CTX *ctx) {
    char header[32], sT[32];
    int hlen = snprintf(header, sizeof(header), "wesolowski-l:");
    int tlen = snprintf(sT, sizeof(sT), "%llu", (unsigned long long)T);
    uint8_t digest[32];
    EVP_MD_CTX *md = EVP_MD_CTX_new();
    EVP_DigestInit_ex(md, EVP_sha256(), NULL);
    EVP_DigestUpdate(md, header, (size_t)hlen);
    EVP_DigestUpdate(md, sN, strlen(sN));
    EVP_DigestUpdate(md, ":", 1);
    EVP_DigestUpdate(md, sx, strlen(sx));
    EVP_DigestUpdate(md, ":", 1);
    EVP_DigestUpdate(md, sy, strlen(sy));
    EVP_DigestUpdate(md, ":", 1);
    EVP_DigestUpdate(md, sT, (size_t)tlen);
    EVP_DigestFinal_ex(md, digest, NULL);
    EVP_MD_CTX_free(md);

    BN_bin2bn(digest, 32, l);
    BN_set_bit(l, 255);
    BN_set_bit(l, 0);
    while (!BN_check_prime(l, ctx, NULL)) BN_add_word(l, 2);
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
            EVEX_1TO8_PIPE_STEP(0); EVEX_1TO8_PIPE_STEP(8);
            EVEX_1TO8_PIPE_STEP(16); EVEX_1TO8_PIPE_STEP(24);
            EVEX_1TO8_PIPE_STEP(32); EVEX_1TO8_PIPE_STEP(40);
            EVEX_1TO8_PIPE_STEP(48); EVEX_1TO8_PIPE_STEP(56);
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

/* Full unroll-40 EVEX {1to8} + parallel s0 (0 loop branches per squaring!) */
__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void ifma_cios_evex_u40_pipe(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
        #define U8_BLOCK(base) do { \
            const uint64_t *ap = &amem[base]; \
            __asm__ volatile("" : : "m"(*(const uint64_t (*)[40])amem)); \
            EVEX_1TO8_PIPE_STEP(0); EVEX_1TO8_PIPE_STEP(8); \
            EVEX_1TO8_PIPE_STEP(16); EVEX_1TO8_PIPE_STEP(24); \
            EVEX_1TO8_PIPE_STEP(32); EVEX_1TO8_PIPE_STEP(40); \
            EVEX_1TO8_PIPE_STEP(48); EVEX_1TO8_PIPE_STEP(56); \
        } while (0)
        U8_BLOCK(0); U8_BLOCK(8); U8_BLOCK(16); U8_BLOCK(24); U8_BLOCK(32);
        #undef U8_BLOCK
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

/* EVEX {1to8} 40x52 Montgomery Mul for Pippenger buckets (in-place r = r * b mod N) */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_mul_evex(uint64_t r[40], const uint64_t a[40], const uint64_t b[40],
                          const uint64_t N[48], uint64_t inv52) {
    __m512i n0 = _mm512_load_si512(N + 0), n1 = _mm512_load_si512(N + 8);
    __m512i n2 = _mm512_load_si512(N + 16), n3 = _mm512_load_si512(N + 24);
    __m512i n4 = _mm512_load_si512(N + 32);
    __m512i b0 = _mm512_loadu_si512(b + 0), b1 = _mm512_loadu_si512(b + 8);
    __m512i b2 = _mm512_loadu_si512(b + 16), b3 = _mm512_loadu_si512(b + 24);
    __m512i b4 = _mm512_loadu_si512(b + 32);
    __m512i vinv = _mm512_set1_epi64((long long)inv52);
    __m512i vmask52 = _mm512_set1_epi64((long long)MASK52);
    __m512i vnot52 = _mm512_set1_epi64((long long)~MASK52);
    __m512i zero = _mm512_setzero_si512();
    __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;

    for (int i = 0; i < 40; i += 8) {
        const uint64_t *ap = &a[i];
        #define MUL_STEP(disp) do { \
            __asm__ ( \
                "vpmadd52luq " #disp "(%[ap])%{1to8%}, %[b0], %[t0]\n\t" \
                "vpmadd52luq " #disp "(%[ap])%{1to8%}, %[b1], %[t1]\n\t" \
                "vpmadd52luq " #disp "(%[ap])%{1to8%}, %[b2], %[t2]\n\t" \
                "vpmadd52luq " #disp "(%[ap])%{1to8%}, %[b3], %[t3]\n\t" \
                "vpmadd52luq " #disp "(%[ap])%{1to8%}, %[b4], %[t4]\n\t" \
                : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4) \
                : [ap] "r"(ap), "m"(*(const uint64_t (*)[8])ap), [b0] "v"(b0), [b1] "v"(b1), [b2] "v"(b2), [b3] "v"(b3), [b4] "v"(b4) \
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
                "vpmadd52huq " #disp "(%[ap])%{1to8%}, %[b0], %[s0]\n\t" \
                "vpmadd52huq " #disp "(%[ap])%{1to8%}, %[b1], %[t1]\n\t" \
                "vpmadd52huq " #disp "(%[ap])%{1to8%}, %[b2], %[t2]\n\t" \
                "vpmadd52huq " #disp "(%[ap])%{1to8%}, %[b3], %[t3]\n\t" \
                "vpmadd52huq " #disp "(%[ap])%{1to8%}, %[b4], %[t4]\n\t" \
                : [s0] "+v"(s0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4) \
                : [ap] "r"(ap), "m"(*(const uint64_t (*)[8])ap), [b0] "v"(b0), [b1] "v"(b1), [b2] "v"(b2), [b3] "v"(b3), [b4] "v"(b4) \
            ); \
            s0 = _mm512_madd52hi_epu64(s0, vm, n0); \
            t1 = _mm512_madd52hi_epu64(t1, vm, n1); \
            t2 = _mm512_madd52hi_epu64(t2, vm, n2); \
            t3 = _mm512_madd52hi_epu64(t3, vm, n3); \
            t4 = _mm512_madd52hi_epu64(t4, vm, n4); \
            t0 = _mm512_add_epi64(s0, vc); \
        } while (0)
        MUL_STEP(0); MUL_STEP(8); MUL_STEP(16); MUL_STEP(24);
        MUL_STEP(32); MUL_STEP(40); MUL_STEP(48); MUL_STEP(56);
        #undef MUL_STEP
    }
    CARRY_NORM_FAST();
    _mm512_storeu_si512(r + 0, t0); _mm512_storeu_si512(r + 8, t1);
    _mm512_storeu_si512(r + 16, t2); _mm512_storeu_si512(r + 24, t3);
    _mm512_storeu_si512(r + 32, t4);
}
#endif

static inline int cmp256(const uint64_t r[4], const uint64_t l[4]) {
    if (r[3] != l[3]) return r[3] > l[3] ? 1 : -1;
    if (r[2] != l[2]) return r[2] > l[2] ? 1 : -1;
    if (r[1] != l[1]) return r[1] > l[1] ? 1 : -1;
    if (r[0] != l[0]) return r[0] > l[0] ? 1 : -1;
    return 0;
}

static inline void sub256(uint64_t r[4], const uint64_t l[4]) {
    uint64_t bw = 0;
    for (int i = 0; i < 4; i++) {
        __uint128_t d = (__uint128_t)r[i] - l[i] - bw;
        r[i] = (uint64_t)d;
        bw = (d >> 127) & 1;
    }
}

static inline void mont_mul256(uint64_t r[4], const uint64_t a[4], const uint64_t b[4],
                               const uint64_t l[4], uint64_t l_inv) {
    uint64_t t[6] = {0};
    for (int i = 0; i < 4; i++) {
        uint64_t c = 0, ai = a[i];
        for (int j = 0; j < 4; j++) {
            __uint128_t p = (__uint128_t)ai * b[j] + t[j] + c;
            t[j] = (uint64_t)p;
            c = (uint64_t)(p >> 64);
        }
        __uint128_t s = (__uint128_t)t[4] + c;
        t[4] = (uint64_t)s;
        t[5] = (uint64_t)(s >> 64);
        uint64_t m = t[0] * l_inv;
        __uint128_t p0 = (__uint128_t)m * l[0] + t[0];
        c = (uint64_t)(p0 >> 64);
        for (int j = 1; j < 4; j++) {
            __uint128_t p = (__uint128_t)m * l[j] + t[j] + c;
            t[j - 1] = (uint64_t)p;
            c = (uint64_t)(p >> 64);
        }
        s = (__uint128_t)t[4] + c;
        t[3] = (uint64_t)s;
        t[4] = t[5] + (uint64_t)(s >> 64);
        t[5] = 0;
    }
    if (t[4] != 0 || cmp256(t, l) >= 0) {
        uint64_t bw = 0;
        for (int i = 0; i < 4; i++) {
            __uint128_t d = (__uint128_t)t[i] - l[i] - bw;
            r[i] = (uint64_t)d;
            bw = (d >> 127) & 1;
        }
    } else {
        memcpy(r, t, 4 * sizeof(uint64_t));
    }
}

static inline uint32_t next_bucket_w(uint64_t r[4], const uint64_t l[4], uint32_t wbits) {
    uint32_t u = 0;
    for (uint32_t bit = 0; bit < wbits; bit++) {
        uint64_t top = r[3] >> 63;
        r[3] = (r[3] << 1) | (r[2] >> 63);
        r[2] = (r[2] << 1) | (r[1] >> 63);
        r[1] = (r[1] << 1) | (r[0] >> 63);
        r[0] <<= 1;
        u <<= 1;
        if (top || cmp256(r, l) >= 0) {
            sub256(r, l);
            u |= 1U;
        }
    }
    return u;
}

#if defined(__x86_64__)
static inline uint32_t next_bucket_w_fast(uint64_t r[4], const uint64_t l[4], uint32_t wbits) {
    uint64_t s0 = r[0] << wbits;
    uint64_t s1 = (r[1] << wbits) | (r[0] >> (64 - wbits));
    uint64_t s2 = (r[2] << wbits) | (r[1] >> (64 - wbits));
    uint64_t s3 = (r[3] << wbits) | (r[2] >> (64 - wbits));
    uint64_t s4 = r[3] >> (64 - wbits);

    uint64_t lo = s3, hi = s4, rem_ignore;
    __asm__("divq %[d]" : "+a"(lo), "=d"(rem_ignore) : "d"(hi), [d]"r"(l[3]) : "cc");
    uint64_t q = lo;

    /* Subtract q * l[0..3] from s0..s4 */
    __uint128_t p0 = (__uint128_t)q * l[0];
    __uint128_t d0 = (__uint128_t)s0 - (uint64_t)p0;
    uint64_t bw = ((d0 >> 127) & 1) + (uint64_t)(p0 >> 64);
    r[0] = (uint64_t)d0;

    __uint128_t p1 = (__uint128_t)q * l[1] + bw;
    __uint128_t d1 = (__uint128_t)s1 - (uint64_t)p1;
    bw = ((d1 >> 127) & 1) + (uint64_t)(p1 >> 64);
    r[1] = (uint64_t)d1;

    __uint128_t p2 = (__uint128_t)q * l[2] + bw;
    __uint128_t d2 = (__uint128_t)s2 - (uint64_t)p2;
    bw = ((d2 >> 127) & 1) + (uint64_t)(p2 >> 64);
    r[2] = (uint64_t)d2;

    __uint128_t p3 = (__uint128_t)q * l[3] + bw;
    __uint128_t d3 = (__uint128_t)s3 - (uint64_t)p3;
    bw = ((d3 >> 127) & 1) + (uint64_t)(p3 >> 64);
    r[3] = (uint64_t)d3;

    int64_t s4_rem = (int64_t)s4 - (int64_t)bw;
    if (s4_rem < 0) {
        q--;
        uint64_t cy = 0;
        for (int i = 0; i < 4; i++) {
            __uint128_t sm = (__uint128_t)r[i] + l[i] + cy;
            r[i] = (uint64_t)sm;
            cy = (uint64_t)(sm >> 64);
        }
    }
    return (uint32_t)q;
}
#endif

#if defined(__x86_64__)
static void prove_e2e_ifma(BIGNUM *pi_out, const BIGNUM *N, const char *sN, const char *sx,
                           const char *sy, uint64_t (*C52)[40], uint64_t M,
                           const uint64_t N52[48], uint64_t inv52, const uint64_t one52[40],
                           const BIGNUM *bnR52inv, uint32_t w, int use_hugepages, BN_CTX *ctx) {
    uint32_t num_buckets = 1U << w;
    uint32_t D = (uint32_t)((BLOCK_SIZE + w - 1) / w);
    uint32_t w0 = (uint32_t)(BLOCK_SIZE - (uint64_t)(D - 1) * w);
    uint64_t T = M * BLOCK_SIZE;

    BIGNUM *l_bn = BN_new(), *two = BN_new(), *exp_b = BN_new(), *step_b = BN_new(), *R256 = BN_new();
    derive_challenge_prime(l_bn, sN, sx, sy, T, ctx);
    uint64_t l_u64[4] = {0};
    BN_bn2lebinpad(l_bn, (unsigned char *)l_u64, 32);
    uint64_t l_inv = mont_inv64(l_u64[0]);

    BN_set_word(two, 2);
    BN_set_word(exp_b, BLOCK_SIZE);
    BN_mod_exp(step_b, two, exp_b, l_bn, ctx);

    uint64_t (*rem_base)[4] = xalloc_aligned(64, sizeof(uint64_t[4]) * (size_t)M);
    BIGNUM *cur_r = BN_new();
    BN_one(cur_r);
    for (int64_t k = (int64_t)M - 1; k >= 0; k--) {
        BN_bn2lebinpad(cur_r, (unsigned char *)rem_base[k], 32);
        if (k > 0) BN_mod_mul(cur_r, cur_r, step_b, l_bn, ctx);
    }

    BN_set_bit(R256, 256);
    BN_nnmod(R256, R256, l_bn, ctx);
    uint64_t (*pow2_mont)[4] = xalloc_aligned(64, sizeof(uint64_t[4]) * (size_t)D);
    BIGNUM *p2 = BN_new();
    for (uint32_t d = 0; d < D; d++) {
        uint32_t bit_offset = (d == 0) ? 0 : (w0 + (d - 1) * w);
        BN_set_word(exp_b, bit_offset);
        BN_mod_exp(p2, two, exp_b, l_bn, ctx);
        BN_mod_mul(p2, p2, R256, l_bn, ctx);
        BN_bn2lebinpad(p2, (unsigned char *)pow2_mont[d], 32);
    }

    uint64_t (*D_acc)[40] = xalloc_aligned(64, sizeof(uint64_t[40]) * (size_t)D);

    #pragma omp parallel
    {
        size_t bsize = sizeof(uint64_t[40]) * (size_t)num_buckets;
        bsize = (bsize + 4095) & ~4095ULL;
        uint64_t (*buckets)[40] = xalloc_aligned(4096, bsize);
        uint8_t *used = calloc(num_buckets, 1);
        if (use_hugepages) madvise(buckets, bsize, MADV_HUGEPAGE);

        #pragma omp for schedule(dynamic, 1)
        for (uint32_t d = 0; d < D; d++) {
            memset(used, 0, num_buckets);
            uint32_t win_bits = (d == 0) ? w0 : w;
            for (uint64_t k = 0; k < M; k++) {
                uint64_t r_u64[4];
                mont_mul256(r_u64, rem_base[k], pow2_mont[d], l_u64, l_inv);
                uint32_t u = next_bucket_w_fast(r_u64, l_u64, win_bits);
                if (u > 0) {
                    if (!used[u]) {
                        memcpy(buckets[u], C52[k], 40 * sizeof(uint64_t));
                        used[u] = 1;
                    } else {
                        ifma_mul_evex(buckets[u], buckets[u], C52[k], N52, inv52);
                    }
                }
            }
            uint64_t running[40] __attribute__((aligned(64)));
            uint64_t dsum[40] __attribute__((aligned(64)));
            memcpy(running, one52, 40 * sizeof(uint64_t));
            memcpy(dsum, one52, 40 * sizeof(uint64_t));
            int has_run = 0;
            for (int32_t v = (int32_t)num_buckets - 1; v >= 1; v--) {
                if (used[v]) {
                    if (!has_run) {
                        memcpy(running, buckets[v], 40 * sizeof(uint64_t));
                        has_run = 1;
                    } else {
                        ifma_mul_evex(running, running, buckets[v], N52, inv52);
                    }
                }
                if (has_run) {
                    ifma_mul_evex(dsum, dsum, running, N52, inv52);
                }
            }
            memcpy(D_acc[d], dsum, 40 * sizeof(uint64_t));
        }
        free(used);
        free(buckets);
    }

    uint64_t pi52[48] __attribute__((aligned(64))) = {0};
    memcpy(pi52, D_acc[0], 40 * sizeof(uint64_t));
    for (uint32_t d = 1; d < D; d++) {
        for (uint32_t s = 0; s < w; s++) ifma_mul_evex(pi52, pi52, pi52, N52, inv52);
        ifma_mul_evex(pi52, pi52, D_acc[d], N52, inv52);
    }

    r52_to_bn(pi_out, pi52);
    BN_mod_mul(pi_out, pi_out, bnR52inv, N, ctx);

    free(D_acc); free(pow2_mont); free(rem_base);
    BN_free(p2); BN_free(cur_r); BN_free(R256); BN_free(step_b);
    BN_free(exp_b); BN_free(two); BN_free(l_bn);
}
#endif

static int verify_proof(const BIGNUM *N, const BIGNUM *x, const BIGNUM *y, const BIGNUM *pi,
                        const char *sN, const char *sx, const char *sy, uint64_t T, BN_CTX *ctx) {
    BIGNUM *l = BN_new(), *r = BN_new(), *two = BN_new(), *exp = BN_new();
    BIGNUM *lhs = BN_new(), *rhs = BN_new();
    derive_challenge_prime(l, sN, sx, sy, T, ctx);
    BN_set_word(two, 2);
    BN_set_word(exp, T);
    BN_mod_exp(r, two, exp, l, ctx);
    BN_mod_exp(lhs, pi, l, N, ctx);
    BN_mod_exp(rhs, x, r, N, ctx);
    BN_mod_mul(lhs, lhs, rhs, N, ctx);
    int ok = (BN_cmp(lhs, y) == 0);
    BN_free(l); BN_free(r); BN_free(two); BN_free(exp); BN_free(lhs); BN_free(rhs);
    return ok;
}

int main(int argc, char **argv) {
    const char *mode = (argc >= 2) ? argv[1] : "all";
    char sN[MOD_HEX + 1], sx0[MOD_HEX + 1];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("genesis.json", "x0", sx0, sizeof(sx0))) {
        fprintf(stderr, "Missing genesis.json\n");
        return 1;
    }

    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *x0 = NULL;
    BN_hex2bn(&N, sN);
    BN_hex2bn(&x0, sx0);

#if defined(__x86_64__)
    if (!__builtin_cpu_supports("avx512ifma")) {
        printf("No AVX-512 IFMA\n");
        return 0;
    }

    uint64_t N52[48] __attribute__((aligned(64))) = {0};
    uint64_t X52[48] __attribute__((aligned(64))) = {0};
    BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *bnOne = BN_new();
    BN_set_bit(bnR52, 2080);
    BN_mod_inverse(bnR52inv, bnR52, N, ctx);
    BN_mod_mul(bnX52, x0, bnR52, N, ctx);
    BN_nnmod(bnOne, bnR52, N, ctx);
    bn_to_r52(N52, N);
    uint64_t one52_pad[48] __attribute__((aligned(64))) = {0};
    bn_to_r52(one52_pad, bnOne);
    uint64_t one52[40] __attribute__((aligned(64)));
    memcpy(one52, one52_pad, sizeof(one52));
    uint64_t inv52 = mont_inv64(N52[0]) & MASK52;

    if (strcmp(mode, "sqr") == 0 || strcmp(mode, "all") == 0) {
        cpu_set_t set0;
        CPU_ZERO(&set0);
        CPU_SET(0, &set0);
        sched_setaffinity(0, sizeof(set0), &set0);
        mlockall(MCL_CURRENT | MCL_FUTURE);

        BIGNUM *ref_y = BN_dup(x0);
        for (int i = 0; i < CHECK_STEPS; i++) BN_mod_sqr(ref_y, ref_y, N, ctx);

        uint64_t steps = 20000000ULL;
        BIGNUM *y = BN_new();

        bn_to_r52(X52, bnX52);
        ifma_cios_evex_u8_pipe(X52, N52, inv52, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        int ok8 = (BN_cmp(y, ref_y) == 0);

        if (ok8) {
            ifma_cios_evex_u8_pipe(X52, N52, inv52, 100000);
            double t0 = now_sec();
            ifma_cios_evex_u8_pipe(X52, N52, inv52, steps);
            double dt = now_sec() - t0;
            printf("  evex_u8_pipe  (20M) | PASS | %.3f M/s | %.2f ns/step (%.3fs)\n",
                   (steps / dt) / 1e6, dt * 1e9 / steps, dt);
        } else {
            printf("  evex_u8_pipe  | FAIL\n");
        }

        bn_to_r52(X52, bnX52);
        ifma_cios_evex_u40_pipe(X52, N52, inv52, CHECK_STEPS);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        int ok40 = (BN_cmp(y, ref_y) == 0);

        if (ok40) {
            ifma_cios_evex_u40_pipe(X52, N52, inv52, 100000);
            double t0 = now_sec();
            ifma_cios_evex_u40_pipe(X52, N52, inv52, steps);
            double dt = now_sec() - t0;
            printf("  evex_u40_pipe (20M) | PASS | %.3f M/s | %.2f ns/step (%.3fs)\n",
                   (steps / dt) / 1e6, dt * 1e9 / steps, dt);
        } else {
            printf("  evex_u40_pipe | FAIL\n");
        }
        BN_free(y); BN_free(ref_y);
    }

    if (strcmp(mode, "prover") == 0 || strcmp(mode, "all") == 0) {
        /* E2E Pippenger prover benchmark: M = 8192 blocks (~268M steps) */
        uint64_t M = 8192;
        size_t csz = (sizeof(uint64_t[40]) * (size_t)M + 4095) & ~4095ULL;
        uint64_t (*C52)[40] = xalloc_aligned(4096, csz);
        madvise(C52, csz, MADV_HUGEPAGE);

        double tc0 = now_sec();
        bn_to_r52(X52, bnX52);
        for (uint64_t k = 0; k < M; k++) {
            memcpy(C52[k], X52, 40 * sizeof(uint64_t));
            ifma_cios_evex_u8_pipe(X52, N52, inv52, BLOCK_SIZE);
        }
        double sqr_dt = now_sec() - tc0;
        BIGNUM *y_std = BN_new(), *pi = BN_new();
        r52_to_bn(y_std, X52);
        BN_mod_mul(y_std, y_std, bnR52inv, N, ctx);
        char sy[MOD_HEX + 1];
        bn_to_hex512(sy, y_std);
        printf("  E2E Sqr (M=%llu, T=%llu): %.2fs (%.3f M/s)\n",
               (unsigned long long)M, (unsigned long long)(M * BLOCK_SIZE), sqr_dt,
               (M * BLOCK_SIZE / sqr_dt) / 1e6);

        uint32_t ws[] = {11, 12, 13, 14};
        for (int idx = 0; idx < 4; idx++) {
            double tp0 = now_sec();
            prove_e2e_ifma(pi, N, sN, sx0, sy, C52, M, N52, inv52, one52, bnR52inv, ws[idx], 1, ctx);
            double pr_dt = now_sec() - tp0;
            int ok = verify_proof(N, x0, y_std, pi, sN, sx0, sy, M * BLOCK_SIZE, ctx);
            printf("  IFMA Lazy+Divq Prover w=%u | Proof: %.2fs | Verify: %s\n",
                   ws[idx], pr_dt, ok ? "VALID" : "INVALID");
        }

        /* Compare directly against baseline OpenSSL BN_MONT prover (w=13) */
        {
            BN_MONT_CTX *mont = BN_MONT_CTX_new();
            BN_MONT_CTX_set(mont, N, ctx);
            BIGNUM **C_bn = malloc(sizeof(BIGNUM *) * (size_t)M);
            BIGNUM *tmp = BN_new();
            for (uint64_t k = 0; k < M; k++) {
                uint64_t tmp52[48] = {0};
                memcpy(tmp52, C52[k], 40 * sizeof(uint64_t));
                r52_to_bn(tmp, tmp52);
                BN_mod_mul(tmp, tmp, bnR52inv, N, ctx);
                C_bn[k] = BN_new();
                BN_to_montgomery(C_bn[k], tmp, mont, ctx);
            }
            BN_free(tmp);

            double tp0 = now_sec();
            uint32_t w = 13, num_buckets = 1U << w;
            uint32_t D = (uint32_t)((BLOCK_SIZE + w - 1) / w);
            uint32_t w0 = (uint32_t)(BLOCK_SIZE - (uint64_t)(D - 1) * w);
            BIGNUM *l_bn = BN_new(), *two = BN_new(), *exp_b = BN_new(), *step_b = BN_new(), *R256 = BN_new();
            derive_challenge_prime(l_bn, sN, sx0, sy, M * BLOCK_SIZE, ctx);
            uint64_t l_u64[4] = {0};
            BN_bn2lebinpad(l_bn, (unsigned char *)l_u64, 32);
            uint64_t l_inv = mont_inv64(l_u64[0]);
            BN_set_word(two, 2);
            BN_set_word(exp_b, BLOCK_SIZE);
            BN_mod_exp(step_b, two, exp_b, l_bn, ctx);
            uint64_t (*rem_base)[4] = xalloc_aligned(64, sizeof(uint64_t[4]) * (size_t)M);
            BIGNUM *cur_r = BN_new();
            BN_one(cur_r);
            for (int64_t k = (int64_t)M - 1; k >= 0; k--) {
                BN_bn2lebinpad(cur_r, (unsigned char *)rem_base[k], 32);
                if (k > 0) BN_mod_mul(cur_r, cur_r, step_b, l_bn, ctx);
            }
            BN_set_bit(R256, 256);
            BN_nnmod(R256, R256, l_bn, ctx);
            uint64_t (*pow2_mont)[4] = xalloc_aligned(64, sizeof(uint64_t[4]) * (size_t)D);
            BIGNUM *p2 = BN_new();
            for (uint32_t d = 0; d < D; d++) {
                uint32_t bit_offset = (d == 0) ? 0 : (w0 + (d - 1) * w);
                BN_set_word(exp_b, bit_offset);
                BN_mod_exp(p2, two, exp_b, l_bn, ctx);
                BN_mod_mul(p2, p2, R256, l_bn, ctx);
                BN_bn2lebinpad(p2, (unsigned char *)pow2_mont[d], 32);
            }
            BIGNUM *one_m = BN_new();
            BN_one(one_m);
            BN_to_montgomery(one_m, one_m, mont, ctx);
            BIGNUM **D_acc = malloc(sizeof(BIGNUM *) * (size_t)D);
            #pragma omp parallel
            {
                BN_CTX *pctx = BN_CTX_new();
                BIGNUM **buckets = malloc(sizeof(BIGNUM *) * num_buckets);
                for (uint32_t v = 1; v < num_buckets; v++) buckets[v] = BN_new();
                #pragma omp for schedule(dynamic, 1)
                for (uint32_t d = 0; d < D; d++) {
                    for (uint32_t v = 1; v < num_buckets; v++) BN_copy(buckets[v], one_m);
                    uint32_t win_bits = (d == 0) ? w0 : w;
                    for (uint64_t k = 0; k < M; k++) {
                        uint64_t r_u64[4];
                        mont_mul256(r_u64, rem_base[k], pow2_mont[d], l_u64, l_inv);
                        uint32_t u = next_bucket_w(r_u64, l_u64, win_bits);
                        if (u > 0) BN_mod_mul_montgomery(buckets[u], buckets[u], C_bn[k], mont, pctx);
                    }
                    BIGNUM *running = BN_dup(one_m), *dsum = BN_dup(one_m);
                    for (int32_t v = (int32_t)num_buckets - 1; v >= 1; v--) {
                        BN_mod_mul_montgomery(running, running, buckets[v], mont, pctx);
                        BN_mod_mul_montgomery(dsum, dsum, running, mont, pctx);
                    }
                    D_acc[d] = dsum;
                    BN_free(running);
                }
                for (uint32_t v = 1; v < num_buckets; v++) BN_free(buckets[v]);
                free(buckets);
                BN_CTX_free(pctx);
            }
            BIGNUM *pi_m = BN_dup(D_acc[0]);
            BN_free(D_acc[0]);
            for (uint32_t d = 1; d < D; d++) {
                for (uint32_t s = 0; s < w; s++) BN_mod_mul_montgomery(pi_m, pi_m, pi_m, mont, ctx);
                BN_mod_mul_montgomery(pi_m, pi_m, D_acc[d], mont, ctx);
                BN_free(D_acc[d]);
            }
            BN_from_montgomery(pi, pi_m, mont, ctx);
            double bn_dt = now_sec() - tp0;
            int ok = verify_proof(N, x0, y_std, pi, sN, sx0, sy, M * BLOCK_SIZE, ctx);
            printf("  OpenSSL BN Prover    w=%u | Proof: %.2fs | Verify: %s\n",
                   w, bn_dt, ok ? "VALID" : "INVALID");
            free(D_acc); free(pow2_mont); free(rem_base);
            BN_free(pi_m); BN_free(one_m); BN_free(p2); BN_free(cur_r); BN_free(R256);
            BN_free(step_b); BN_free(exp_b); BN_free(two); BN_free(l_bn);
            for (uint64_t k = 0; k < M; k++) BN_free(C_bn[k]);
            free(C_bn); BN_MONT_CTX_free(mont);
        }
        BN_free(y_std); BN_free(pi); free(C52);
    }

    BN_free(bnOne); BN_free(bnR52); BN_free(bnR52inv); BN_free(bnX52);
#endif
    BN_free(N); BN_free(x0); BN_CTX_free(ctx);
    return 0;
}
