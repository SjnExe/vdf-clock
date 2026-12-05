// Deep Micro-Arch Benchmark: Zero-Stall u40, Unified ASM, Ternary OR Carry, Prefetched Prover
#define _GNU_SOURCE
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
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

#define MOD_HEX 512
#define BLOCK_SIZE 32768ULL
#define LIMBS52 40
#define MASK52 0x000fffffffffffffULL
#define CHECK_STEPS 2000
#define BENCH_STEPS 20000000ULL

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

#define CARRY_NORM_TERN() do { \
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
    __m512i or012 = _mm512_ternarylogic_epi64(t0, t1, t2, 0xFE); \
    __m512i or_all = _mm512_ternarylogic_epi64(or012, t3, t4, 0xFE); \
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
            or012 = _mm512_ternarylogic_epi64(t0, t1, t2, 0xFE); \
            or_all = _mm512_ternarylogic_epi64(or012, t3, t4, 0xFE); \
        } while (_mm512_test_epi64_mask(or_all, vnot52)); \
    } \
} while (0)

/* K1: Baseline mem_pair */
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

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void k_mem_pair(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
        for (int i = 0; i < 40; i += 2) { CIOS_MEM_STEP(i); CIOS_MEM_STEP(i + 1); }
        CARRY_NORM_TERN();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* K2: Full-unrolled 40-step C intrinsics with register broadcast on i=0 (eliminates L1 store-to-load stall) + s0 pipe! */
#define CIOS_VAI_PIPE_STEP(vai_expr) do { \
    __m512i vai = (vai_expr); \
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
    __m512i s0 = _mm512_alignr_epi64(t1, t0, 1); \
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

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void k_mem_u40_nostall(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
        /* i=0 broadcast from register a0 while amem[0..39] stores retire! */
        CIOS_VAI_PIPE_STEP(_mm512_broadcastq_epi64(_mm512_castsi512_si128(a0)));
        #define RUN8(base) \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 0])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 1])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 2])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 3])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 4])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 5])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 6])); \
            CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[(base) + 7]))
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[1]));
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[2]));
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[3]));
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[4]));
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[5]));
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[6]));
        CIOS_VAI_PIPE_STEP(_mm512_set1_epi64((long long)amem[7]));
        RUN8(8); RUN8(16); RUN8(24); RUN8(32);
        #undef RUN8
        CARRY_NORM_TERN();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* K3: Unified Single-ASM-Block EVEX {1to8} Step (zero split-asm compiler barriers, t0 chain scheduled first!) */
#define UNIFIED_ASM_STEP(disp) do { \
    __m512i vm, vc, s0; \
    __asm__ ( \
        /* t0 critical chain dispatched IMMEDIATELY */ \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a0], %[t0]\n\t" \
        "vpxord %[vm], %[vm], %[vm]\n\t" \
        "vpmadd52luq %[vinv], %[t0], %[vm]\n\t" \
        /* a1..a4 lo run while vm computes (4c shadow) */ \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a1], %[t1]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a2], %[t2]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a3], %[t3]\n\t" \
        "vpmadd52luq " #disp "(%[amem])%{1to8%}, %[a4], %[t4]\n\t" \
        /* broadcast lane 0 of vm via zero-index ZMM (3c) */ \
        "vpermq %[vm], %[zero], %[vm]\n\t" \
        /* n0_lo -> vc -> s0_align */ \
        "vpmadd52luq %[n0], %[vm], %[t0]\n\t" \
        "vpsrlq $52, %[t0], %[vc] %{%[k1]%}%{z%}\n\t" \
        "vpmadd52luq %[n1], %[vm], %[t1]\n\t" \
        "vpmadd52luq %[n2], %[vm], %[t2]\n\t" \
        "vpmadd52luq %[n3], %[vm], %[t3]\n\t" \
        "vpmadd52luq %[n4], %[vm], %[t4]\n\t" \
        "valignq $1, %[t0], %[t1], %[s0]\n\t" \
        "valignq $1, %[t1], %[t2], %[t1]\n\t" \
        "valignq $1, %[t2], %[t3], %[t2]\n\t" \
        "valignq $1, %[t3], %[t4], %[t3]\n\t" \
        "valignq $1, %[t4], %[zero], %[t4]\n\t" \
        /* s0 critical path hi BEFORE t1..t4 hi! */ \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a0], %[s0]\n\t" \
        "vpmadd52huq %[n0], %[vm], %[s0]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a1], %[t1]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a2], %[t2]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a3], %[t3]\n\t" \
        "vpmadd52huq " #disp "(%[amem])%{1to8%}, %[a4], %[t4]\n\t" \
        "vpmadd52huq %[n1], %[vm], %[t1]\n\t" \
        "vpmadd52huq %[n2], %[vm], %[t2]\n\t" \
        "vpmadd52huq %[n3], %[vm], %[t3]\n\t" \
        "vpmadd52huq %[n4], %[vm], %[t4]\n\t" \
        "vpaddq %[vc], %[s0], %[t0]\n\t" \
        : [t0] "+v"(t0), [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4), \
          [vm] "=&v"(vm), [vc] "=&v"(vc), [s0] "=&v"(s0) \
        : [amem] "r"(amem), "m"(*(const uint64_t (*)[40])amem), \
          [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3), [a4] "v"(a4), \
          [n0] "v"(n0), [n1] "v"(n1), [n2] "v"(n2), [n3] "v"(n3), [n4] "v"(n4), \
          [vinv] "v"(vinv), [zero] "v"(zero), [k1] "Yk"(k1) \
    ); \
} while (0)

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void k_unified_asm_u40(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
    __mmask8 k1 = 1;
    uint64_t amem[40] __attribute__((aligned(64)));
    _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
    _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
    _mm512_store_si512(amem + 32, a4);

    for (uint64_t s = 0; s < steps; s++) {
        __m512i t0 = zero, t1 = zero, t2 = zero, t3 = zero, t4 = zero;
        UNIFIED_ASM_STEP(0); UNIFIED_ASM_STEP(8); UNIFIED_ASM_STEP(16); UNIFIED_ASM_STEP(24);
        UNIFIED_ASM_STEP(32); UNIFIED_ASM_STEP(40); UNIFIED_ASM_STEP(48); UNIFIED_ASM_STEP(56);
        UNIFIED_ASM_STEP(64); UNIFIED_ASM_STEP(72); UNIFIED_ASM_STEP(80); UNIFIED_ASM_STEP(88);
        UNIFIED_ASM_STEP(96); UNIFIED_ASM_STEP(104); UNIFIED_ASM_STEP(112); UNIFIED_ASM_STEP(120);
        UNIFIED_ASM_STEP(128); UNIFIED_ASM_STEP(136); UNIFIED_ASM_STEP(144); UNIFIED_ASM_STEP(152);
        UNIFIED_ASM_STEP(160); UNIFIED_ASM_STEP(168); UNIFIED_ASM_STEP(176); UNIFIED_ASM_STEP(184);
        UNIFIED_ASM_STEP(192); UNIFIED_ASM_STEP(200); UNIFIED_ASM_STEP(208); UNIFIED_ASM_STEP(216);
        UNIFIED_ASM_STEP(224); UNIFIED_ASM_STEP(232); UNIFIED_ASM_STEP(240); UNIFIED_ASM_STEP(248);
        UNIFIED_ASM_STEP(256); UNIFIED_ASM_STEP(264); UNIFIED_ASM_STEP(272); UNIFIED_ASM_STEP(280);
        UNIFIED_ASM_STEP(288); UNIFIED_ASM_STEP(296); UNIFIED_ASM_STEP(304); UNIFIED_ASM_STEP(312);
        CARRY_NORM_TERN();
        a0 = t0; a1 = t1; a2 = t2; a3 = t3; a4 = t4;
        _mm512_store_si512(amem + 0, a0); _mm512_store_si512(amem + 8, a1);
        _mm512_store_si512(amem + 16, a2); _mm512_store_si512(amem + 24, a3);
        _mm512_store_si512(amem + 32, a4);
    }
    _mm512_store_si512(a + 0, a0); _mm512_store_si512(a + 8, a1);
    _mm512_store_si512(a + 16, a2); _mm512_store_si512(a + 24, a3);
    _mm512_store_si512(a + 32, a4);
}

/* Prover Mul A: C52 sequential (a) via set1 broadcast, buckets[u] (b) loaded once */
__attribute__((target("avx512f,avx512ifma,avx512vl")))
static void ifma_mul_mem(uint64_t r[40], const uint64_t a[40], const uint64_t b[40],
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
        __m512i s0 = _mm512_alignr_epi64(t1, t0, 1);
        t1 = _mm512_alignr_epi64(t2, t1, 1);
        t2 = _mm512_alignr_epi64(t3, t2, 1);
        t3 = _mm512_alignr_epi64(t4, t3, 1);
        t4 = _mm512_alignr_epi64(zero, t4, 1);
        s0 = _mm512_madd52hi_epu64(s0, vai, b0);
        s0 = _mm512_madd52hi_epu64(s0, vm, n0);
        t1 = _mm512_madd52hi_epu64(t1, vai, b1);
        t2 = _mm512_madd52hi_epu64(t2, vai, b2);
        t3 = _mm512_madd52hi_epu64(t3, vai, b3);
        t4 = _mm512_madd52hi_epu64(t4, vai, b4);
        t1 = _mm512_madd52hi_epu64(t1, vm, n1);
        t2 = _mm512_madd52hi_epu64(t2, vm, n2);
        t3 = _mm512_madd52hi_epu64(t3, vm, n3);
        t4 = _mm512_madd52hi_epu64(t4, vm, n4);
        t0 = _mm512_add_epi64(s0, vc);
    }
    CARRY_NORM_TERN();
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
    __uint128_t p0 = (__uint128_t)q * l[0], d0 = (__uint128_t)s0 - (uint64_t)p0;
    uint64_t bw = ((d0 >> 127) & 1) + (uint64_t)(p0 >> 64);
    r[0] = (uint64_t)d0;
    __uint128_t p1 = (__uint128_t)q * l[1] + bw, d1 = (__uint128_t)s1 - (uint64_t)p1;
    bw = ((d1 >> 127) & 1) + (uint64_t)(p1 >> 64);
    r[1] = (uint64_t)d1;
    __uint128_t p2 = (__uint128_t)q * l[2] + bw, d2 = (__uint128_t)s2 - (uint64_t)p2;
    bw = ((d2 >> 127) & 1) + (uint64_t)(p2 >> 64);
    r[2] = (uint64_t)d2;
    __uint128_t p3 = (__uint128_t)q * l[3] + bw, d3 = (__uint128_t)s3 - (uint64_t)p3;
    bw = ((d3 >> 127) & 1) + (uint64_t)(p3 >> 64);
    r[3] = (uint64_t)d3;
    if ((int64_t)s4 - (int64_t)bw < 0) {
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

typedef struct {
    atomic_uint next_d;
    uint32_t D, w, w0, num_buckets;
    uint64_t M, l_u64[4], l_inv;
    uint64_t (*rem_base)[4];
    uint64_t (*pow2_mont)[4];
    uint64_t (*C52)[40];
    uint64_t (*D_acc52)[40];
    const uint64_t *N52, *one52;
    uint64_t inv52;
    int use_prefetch;
} pbench_t;

static void *pbench_worker(void *arg) {
    pbench_t *S = (pbench_t *)arg;
    size_t bsize = (sizeof(uint64_t[40]) * (size_t)S->num_buckets + 4095) & ~4095ULL;
    uint64_t (*buckets)[40] = xalloc_aligned(4096, bsize);
    uint8_t *used = calloc(S->num_buckets, 1);
    madvise(buckets, bsize, MADV_HUGEPAGE);

    uint32_t d;
    while ((d = atomic_fetch_add_explicit(&S->next_d, 1, memory_order_relaxed)) < S->D) {
        memset(used, 0, S->num_buckets);
        uint32_t win_bits = (d == 0) ? S->w0 : S->w;
        if (S->use_prefetch) {
            uint64_t k = 0;
            for (; k + 8 <= S->M; k += 8) {
                uint32_t u[8];
                for (int j = 0; j < 8; j++) {
                    uint64_t r_u64[4];
                    mont_mul256(r_u64, S->rem_base[k + j], S->pow2_mont[d], S->l_u64, S->l_inv);
                    u[j] = next_bucket_w_fast(r_u64, S->l_u64, win_bits);
                    if (u[j] > 0) {
                        __builtin_prefetch(&used[u[j]], 1, 1);
                        __builtin_prefetch(buckets[u[j]], 1, 1);
                    }
                }
                for (int j = 0; j < 8; j++) {
                    uint32_t uj = u[j];
                    if (uj > 0) {
                        if (!used[uj]) {
                            memcpy(buckets[uj], S->C52[k + j], 40 * sizeof(uint64_t));
                            used[uj] = 1;
                        } else {
                            ifma_mul_mem(buckets[uj], S->C52[k + j], buckets[uj], S->N52, S->inv52);
                        }
                    }
                }
            }
            for (; k < S->M; k++) {
                uint64_t r_u64[4];
                mont_mul256(r_u64, S->rem_base[k], S->pow2_mont[d], S->l_u64, S->l_inv);
                uint32_t u = next_bucket_w_fast(r_u64, S->l_u64, win_bits);
                if (u > 0) {
                    if (!used[u]) { memcpy(buckets[u], S->C52[k], 320); used[u] = 1; }
                    else ifma_mul_mem(buckets[u], S->C52[k], buckets[u], S->N52, S->inv52);
                }
            }
        } else {
            for (uint64_t k = 0; k < S->M; k++) {
                uint64_t r_u64[4];
                mont_mul256(r_u64, S->rem_base[k], S->pow2_mont[d], S->l_u64, S->l_inv);
                uint32_t u = next_bucket_w_fast(r_u64, S->l_u64, win_bits);
                if (u > 0) {
                    if (!used[u]) { memcpy(buckets[u], S->C52[k], 320); used[u] = 1; }
                    else ifma_mul_mem(buckets[u], S->C52[k], buckets[u], S->N52, S->inv52);
                }
            }
        }
        uint64_t running[40] __attribute__((aligned(64)));
        uint64_t dsum[40] __attribute__((aligned(64)));
        memcpy(running, S->one52, 320);
        memcpy(dsum, S->one52, 320);
        int has_run = 0;
        for (int32_t v = (int32_t)S->num_buckets - 1; v >= 1; v--) {
            if (used[v]) {
                if (!has_run) { memcpy(running, buckets[v], 320); has_run = 1; }
                else ifma_mul_mem(running, buckets[v], running, S->N52, S->inv52);
            }
            if (has_run) ifma_mul_mem(dsum, running, dsum, S->N52, S->inv52);
        }
        memcpy(S->D_acc52[d], dsum, 320);
    }
    free(used); free(buckets);
    return NULL;
}
#endif

int main(int argc, char **argv) {
    const char *label = (argc >= 2) ? argv[1] : "default";
    char sN[MOD_HEX + 1], sx0[MOD_HEX + 1];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("genesis.json", "x0", sx0, sizeof(sx0))) return 1;

    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *x0 = NULL;
    BN_hex2bn(&N, sN); BN_hex2bn(&x0, sx0);
    printf("=== %s ===\n", label);

#if defined(__x86_64__)
    if (!__builtin_cpu_supports("avx512ifma")) { printf("No IFMA\n"); return 0; }
    cpu_set_t set0; CPU_ZERO(&set0); CPU_SET(0, &set0); sched_setaffinity(0, sizeof(set0), &set0);
    mlockall(MCL_CURRENT | MCL_FUTURE);

    uint64_t N52[48] __attribute__((aligned(64))) = {0};
    uint64_t X52[48] __attribute__((aligned(64))) = {0};
    BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *bnOne = BN_new(), *y = BN_new();
    BN_set_bit(bnR52, 2080);
    BN_mod_inverse(bnR52inv, bnR52, N, ctx);
    BN_mod_mul(bnX52, x0, bnR52, N, ctx);
    BN_nnmod(bnOne, bnR52, N, ctx);
    bn_to_r52(N52, N);
    uint64_t one52_pad[48] = {0}, one52[40] __attribute__((aligned(64)));
    bn_to_r52(one52_pad, bnOne);
    memcpy(one52, one52_pad, sizeof(one52));
    uint64_t inv52 = mont_inv64(N52[0]) & MASK52;

    BIGNUM *ref = BN_dup(x0);
    for (int i = 0; i < CHECK_STEPS; i++) BN_mod_sqr(ref, ref, N, ctx);

    #define BK(nm, fn) do { \
        bn_to_r52(X52, bnX52); fn(X52, N52, inv52, CHECK_STEPS); \
        r52_to_bn(y, X52); BN_mod_mul(y, y, bnR52inv, N, ctx); \
        if (BN_cmp(y, ref) == 0) { \
            fn(X52, N52, inv52, 100000); \
            double t0 = now_sec(); fn(X52, N52, inv52, BENCH_STEPS); double dt = now_sec() - t0; \
            printf("  %-22s | PASS | %.3f M/s | %.2f ns/step\n", nm, (BENCH_STEPS / dt) / 1e6, dt * 1e9 / BENCH_STEPS); \
        } else printf("  %-22s | FAIL\n", nm); \
    } while (0)

    BK("k_mem_pair", k_mem_pair);
    BK("k_mem_u40_nostall", k_mem_u40_nostall);
    BK("k_unified_asm_u40", k_unified_asm_u40);

    /* Prover stress benchmark: M = 16384 (~536M steps), test w=13, 14, 15 + prefetch=0/1 */
    if (argc >= 3 && strcmp(argv[2], "prover") == 0) {
        int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
        cpu_set_t full; CPU_ZERO(&full);
        for (int c = 0; c < ncpus && c < CPU_SETSIZE; c++) CPU_SET(c, &full);
        sched_setaffinity(0, sizeof(full), &full);

        uint64_t M = 16384;
        size_t csz = (sizeof(uint64_t[40]) * M + 4095) & ~4095ULL;
        uint64_t (*C52)[40] = xalloc_aligned(4096, csz);
        madvise(C52, csz, MADV_HUGEPAGE);
        bn_to_r52(X52, bnX52);
        for (uint64_t k = 0; k < M; k++) { memcpy(C52[k], X52, 320); k_mem_u40_nostall(X52, N52, inv52, BLOCK_SIZE); }
        r52_to_bn(y, X52); BN_mod_mul(y, y, bnR52inv, N, ctx);
        char sy[MOD_HEX + 1]; bn_to_hex512(sy, y);

        uint32_t ws[] = {12, 13, 14, 15};
        for (int wi = 0; wi < 4; wi++) {
            for (int pf = 0; pf <= 1; pf++) {
                uint32_t w = ws[wi], nb = 1U << w, D = (uint32_t)((BLOCK_SIZE + w - 1) / w);
                uint32_t w0 = (uint32_t)(BLOCK_SIZE - (uint64_t)(D - 1) * w);
                double tp0 = now_sec();
                BIGNUM *l_bn = BN_new(), *two = BN_new(), *eb = BN_new(), *sb = BN_new(), *R256 = BN_new();
                derive_challenge_prime(l_bn, sN, sx0, sy, M * BLOCK_SIZE, ctx);
                pbench_t S; memset(&S, 0, sizeof(S)); atomic_init(&S.next_d, 0);
                S.D = D; S.w = w; S.w0 = w0; S.num_buckets = nb; S.M = M;
                S.C52 = C52; S.N52 = N52; S.one52 = one52; S.inv52 = inv52; S.use_prefetch = pf;
                BN_bn2lebinpad(l_bn, (unsigned char *)S.l_u64, 32); S.l_inv = mont_inv64(S.l_u64[0]);
                BN_set_word(two, 2); BN_set_word(eb, BLOCK_SIZE); BN_mod_exp(sb, two, eb, l_bn, ctx);
                S.rem_base = xalloc_aligned(64, sizeof(uint64_t[4]) * M);
                BIGNUM *cr = BN_new(); BN_one(cr);
                for (int64_t k = (int64_t)M - 1; k >= 0; k--) {
                    BN_bn2lebinpad(cr, (unsigned char *)S.rem_base[k], 32);
                    if (k > 0) BN_mod_mul(cr, cr, sb, l_bn, ctx);
                }
                BN_set_bit(R256, 256); BN_nnmod(R256, R256, l_bn, ctx);
                S.pow2_mont = xalloc_aligned(64, sizeof(uint64_t[4]) * D);
                BIGNUM *p2 = BN_new();
                for (uint32_t d = 0; d < D; d++) {
                    BN_set_word(eb, d == 0 ? 0 : (w0 + (d - 1) * w));
                    BN_mod_exp(p2, two, eb, l_bn, ctx); BN_mod_mul(p2, p2, R256, l_bn, ctx);
                    BN_bn2lebinpad(p2, (unsigned char *)S.pow2_mont[d], 32);
                }
                S.D_acc52 = xalloc_aligned(64, sizeof(uint64_t[40]) * D);
                pthread_t *tids = malloc(sizeof(pthread_t) * ncpus);
                for (int t = 1; t < ncpus; t++) pthread_create(&tids[t], NULL, pbench_worker, &S);
                pbench_worker(&S);
                for (int t = 1; t < ncpus; t++) pthread_join(tids[t], NULL);
                free(tids);
                uint64_t pi52[48] __attribute__((aligned(64))) = {0};
                memcpy(pi52, S.D_acc52[0], 320);
                for (uint32_t d = 1; d < D; d++) {
                    for (uint32_t s = 0; s < w; s++) ifma_mul_mem(pi52, pi52, pi52, N52, inv52);
                    ifma_mul_mem(pi52, pi52, S.D_acc52[d], N52, inv52);
                }
                BIGNUM *pi = BN_new(); r52_to_bn(pi, pi52); BN_mod_mul(pi, pi, bnR52inv, N, ctx);
                double dt = now_sec() - tp0;

                BIGNUM *lhs = BN_new(), *rhs = BN_new(), *r = BN_new();
                BN_set_word(eb, M * BLOCK_SIZE); BN_mod_exp(r, two, eb, l_bn, ctx);
                BN_mod_exp(lhs, pi, l_bn, N, ctx); BN_mod_exp(rhs, x0, r, N, ctx);
                BN_mod_mul(lhs, lhs, rhs, N, ctx);
                printf("  Prover w=%u pf=%d (M=16384) | %.2fs | %s\n", w, pf, dt, BN_cmp(lhs, y) == 0 ? "VALID" : "INVALID");
                BN_free(lhs); BN_free(rhs); BN_free(r); BN_free(pi);
                free(S.D_acc52); free(S.pow2_mont); free(S.rem_base);
                BN_free(p2); BN_free(cr); BN_free(R256); BN_free(sb); BN_free(eb); BN_free(two); BN_free(l_bn);
            }
        }
        free(C52);
    }
    BN_free(ref); BN_free(bnOne); BN_free(bnX52); BN_free(bnR52inv); BN_free(bnR52); BN_free(y);
#endif
    BN_free(N); BN_free(x0); BN_CTX_free(ctx);
    return 0;
}
