// Compile (Clang/GCC): cc -O3 -march=native -flto -pthread vdf.c ifma_asm.S -lcrypto -o vdf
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

#define MOD_BITS 2048
#define MOD_BYTES 256
#define MOD_HEX 512
#define BLOCK_SIZE 32768ULL
#define MAX_PIP_W 17
#define LIMBS52 40
#define MASK52 0x000fffffffffffffULL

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
    if (posix_memalign(&p, align, size) != 0) {
        perror("posix_memalign");
        exit(1);
    }
    return p;
}

static void bn_to_hex512(char out[MOD_HEX + 1], const BIGNUM *bn) {
    char *raw = BN_bn2hex(bn);
    size_t len = strlen(raw);
    memset(out, '0', MOD_HEX);
    if (len <= MOD_HEX) {
        memcpy(out + (MOD_HEX - len), raw, len);
    } else {
        memcpy(out, raw + (len - MOD_HEX), MOD_HEX);
    }
    for (int i = 0; i < MOD_HEX; i++) {
        if (out[i] >= 'A' && out[i] <= 'F') out[i] += 32;
    }
    out[MOD_HEX] = 0;
    OPENSSL_free(raw);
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
    while (!BN_check_prime(l, ctx, NULL)) {
        BN_add_word(l, 2);
    }
}

static int verify_proof_internal(const BIGNUM *N, const BIGNUM *x, const BIGNUM *y,
                                 const BIGNUM *pi, const char *sN, const char *sx,
                                 const char *sy, uint64_t T, BN_CTX *ctx) {
    if (T == 0) return 1;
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
    BN_free(l); BN_free(r); BN_free(two); BN_free(exp);
    BN_free(lhs); BN_free(rhs);
    return ok;
}

static int has_small_factor(const BIGNUM *N) {
    static uint8_t is_comp[1048576];
    static int sieve_ready = 0;
    if (!sieve_ready) {
        for (uint32_t i = 3; i < 1024; i += 2) {
            if (!is_comp[i]) {
                for (uint32_t j = i * i; j < 1048576; j += 2 * i) is_comp[j] = 1;
            }
        }
        sieve_ready = 1;
    }
    for (uint32_t p = 3; p < 1048576; p += 2) {
        if (!is_comp[p] && BN_mod_word(N, p) == 0) return 1;
    }
    return 0;
}

static void cmd_init(const char *seed) {
    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = BN_new(), *x0 = BN_new(), *g = BN_new();

    uint8_t nbuf[MOD_BYTES];
    for (uint32_t ctr = 0; ctr < MOD_BYTES / 32; ctr++) {
        EVP_MD_CTX *md = EVP_MD_CTX_new();
        EVP_DigestInit_ex(md, EVP_sha256(), NULL);
        EVP_DigestUpdate(md, seed, strlen(seed));
        EVP_DigestUpdate(md, &ctr, sizeof(ctr));
        EVP_DigestFinal_ex(md, nbuf + ctr * 32, NULL);
        EVP_MD_CTX_free(md);
    }
    BN_bin2bn(nbuf, MOD_BYTES, N);
    BN_set_bit(N, MOD_BITS - 1);
    BN_set_bit(N, 0);
    while (has_small_factor(N)) BN_add_word(N, 2);

    uint8_t xbuf[32];
    EVP_MD_CTX *md = EVP_MD_CTX_new();
    EVP_DigestInit_ex(md, EVP_sha256(), NULL);
    EVP_DigestUpdate(md, "x0:", 3);
    EVP_DigestUpdate(md, seed, strlen(seed));
    EVP_DigestFinal_ex(md, xbuf, NULL);
    EVP_MD_CTX_free(md);

    BN_bin2bn(xbuf, 32, x0);
    BN_nnmod(x0, x0, N, ctx);
    for (;;) {
        BN_gcd(g, x0, N, ctx);
        if (BN_is_one(g) && !BN_is_zero(x0)) break;
        BN_add_word(x0, 1);
    }

    char sN[MOD_HEX + 1], sx0[MOD_HEX + 1];
    bn_to_hex512(sN, N);
    bn_to_hex512(sx0, x0);

    FILE *fg = fopen("genesis.json", "w");
    if (!fg) { perror("fopen genesis.json"); exit(1); }
    fprintf(fg, "{\n  \"algorithm\": \"Wesolowski-RSA-UFO-2048\",\n  \"seed\": \"%s\",\n  \"N\": \"%s\",\n  \"x0\": \"%s\"\n}\n",
            seed, sN, sx0);
    fclose(fg);

    FILE *fs = fopen("state.json", "w");
    if (!fs) { perror("fopen state.json"); exit(1); }
    fprintf(fs, "{\n  \"T_total\": 0,\n  \"T_window\": 0,\n  \"x_start\": \"%s\",\n  \"y\": \"%s\",\n  \"pi\": \"%0*d1\"\n}\n",
            sx0, sx0, MOD_HEX - 1, 0);
    fclose(fs);

    FILE *fe = fopen("epoch.bin", "wb");
    if (fe) fclose(fe);

    BN_free(N); BN_free(x0); BN_free(g); BN_CTX_free(ctx);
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
 * AVX-512 IFMA Squaring & Multiplication Kernels (x86_64 Zen4/5/Xeon)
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

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void ifma_sqr_or_norm(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
static void ifma_sqr_mem_pair(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
static void ifma_sqr_evex_u8_pipe(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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

__attribute__((noinline, target("avx512f,avx512ifma,avx512vl")))
static void ifma_sqr_evex_u40_pipe(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
        #define U8_BLK(base) do { \
            const uint64_t *ap = &amem[base]; \
            __asm__ volatile("" : : "m"(*(const uint64_t (*)[40])amem)); \
            EVEX_1TO8_PIPE_STEP(0); EVEX_1TO8_PIPE_STEP(8); \
            EVEX_1TO8_PIPE_STEP(16); EVEX_1TO8_PIPE_STEP(24); \
            EVEX_1TO8_PIPE_STEP(32); EVEX_1TO8_PIPE_STEP(40); \
            EVEX_1TO8_PIPE_STEP(48); EVEX_1TO8_PIPE_STEP(56); \
        } while (0)
        U8_BLK(0); U8_BLK(8); U8_BLK(16); U8_BLK(24); U8_BLK(32);
        #undef U8_BLK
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
        __m512i h0 = _mm512_madd52hi_epu64(zero, vai, b0);
        __m512i vm = _mm512_madd52lo_epu64(zero, t0, vinv);
        t1 = _mm512_madd52lo_epu64(t1, vai, b1);
        __m512i h1 = _mm512_madd52hi_epu64(zero, vai, b1);
        t2 = _mm512_madd52lo_epu64(t2, vai, b2);
        __m512i h2 = _mm512_madd52hi_epu64(zero, vai, b2);
        t3 = _mm512_madd52lo_epu64(t3, vai, b3);
        __m512i h3 = _mm512_madd52hi_epu64(zero, vai, b3);
        t4 = _mm512_madd52lo_epu64(t4, vai, b4);
        __m512i h4 = _mm512_madd52hi_epu64(zero, vai, b4);

        vm = _mm512_broadcastq_epi64(_mm512_castsi512_si128(vm));
        t0 = _mm512_madd52lo_epu64(t0, vm, n0);
        h0 = _mm512_madd52hi_epu64(h0, vm, n0);
        __m512i vc = _mm512_maskz_srli_epi64(0x01, t0, 52);
        t1 = _mm512_madd52lo_epu64(t1, vm, n1);
        h1 = _mm512_madd52hi_epu64(h1, vm, n1);
        t2 = _mm512_madd52lo_epu64(t2, vm, n2);
        h2 = _mm512_madd52hi_epu64(h2, vm, n2);
        t3 = _mm512_madd52lo_epu64(t3, vm, n3);
        h3 = _mm512_madd52hi_epu64(h3, vm, n3);
        t4 = _mm512_madd52lo_epu64(t4, vm, n4);
        h4 = _mm512_madd52hi_epu64(h4, vm, n4);

        t0 = _mm512_alignr_epi64(t1, t0, 1);
        t1 = _mm512_alignr_epi64(t2, t1, 1);
        t2 = _mm512_alignr_epi64(t3, t2, 1);
        t3 = _mm512_alignr_epi64(t4, t3, 1);
        t4 = _mm512_alignr_epi64(zero, t4, 1);
        h0 = _mm512_add_epi64(h0, vc);
        t0 = _mm512_add_epi64(t0, h0);
        t1 = _mm512_add_epi64(t1, h1);
        t2 = _mm512_add_epi64(t2, h2);
        t3 = _mm512_add_epi64(t3, h3);
        t4 = _mm512_add_epi64(t4, h4);
    }
    CARRY_NORM_FAST();
    _mm512_storeu_si512(r + 0, t0); _mm512_storeu_si512(r + 8, t1);
    _mm512_storeu_si512(r + 16, t2); _mm512_storeu_si512(r + 24, t3);
    _mm512_storeu_si512(r + 32, t4);
}

typedef void (*ifma_sqr_fn)(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);

#if defined(__x86_64__)
extern void ifma_asm_evex_u40(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_reg_u40(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_u40_xmmvc(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_parhi_u40(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_sos_r1(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_sos_r2(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_pipe15_u40(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
extern void ifma_asm_pipe14_u40(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps);
#endif

typedef struct {
    const char *name;
    ifma_sqr_fn fn;
} sqr_candidate_t;

static const sqr_candidate_t IFMA_CANDIDATES[] = {
    {"ifma_or_norm", ifma_sqr_or_norm},
    {"ifma_mem_pair", ifma_sqr_mem_pair},
    {"ifma_evex_u8_pipe", ifma_sqr_evex_u8_pipe},
    {"ifma_evex_u40_pipe", ifma_sqr_evex_u40_pipe},
    {"ifma_asm_evex_u40", ifma_asm_evex_u40},
    {"ifma_asm_reg_u40", ifma_asm_reg_u40},
    {"ifma_asm_u40_xmmvc", ifma_asm_u40_xmmvc},
    {"ifma_asm_parhi_u40", ifma_asm_parhi_u40},
    {"ifma_asm_sos_r1", ifma_asm_sos_r1},
    {"ifma_asm_sos_r2", ifma_asm_sos_r2},
    {"ifma_asm_pipe15_u40", ifma_asm_pipe15_u40},
    {"ifma_asm_pipe14_u40", ifma_asm_pipe14_u40},
};
#define NUM_IFMA_CANDS ((int)(sizeof(IFMA_CANDIDATES) / sizeof(IFMA_CANDIDATES[0])))

static const sqr_candidate_t *select_best_ifma_kernel(const char *requested, const BIGNUM *N,
                                                      const BIGNUM *x0, const uint64_t N52[48],
                                                      uint64_t inv52, BN_CTX *ctx,
                                                      double *out_best_ms, int verbose) {
    if (requested && strcmp(requested, "auto") != 0) {
        for (int i = 0; i < NUM_IFMA_CANDS; i++) {
            if (strcmp(requested, IFMA_CANDIDATES[i].name) == 0) {
                if (out_best_ms) *out_best_ms = 0.0;
                return &IFMA_CANDIDATES[i];
            }
        }
    }

    const uint64_t chk = 1000, bench = 200000;
    BIGNUM *ref = BN_dup(x0), *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *y = BN_new();
    for (uint64_t s = 0; s < chk; s++) BN_mod_sqr(ref, ref, N, ctx);
    BN_set_bit(bnR52, 2080);
    BN_mod_inverse(bnR52inv, bnR52, N, ctx);
    BN_mod_mul(bnX52, x0, bnR52, N, ctx);

    uint64_t X52[48] __attribute__((aligned(64))) = {0};
    const sqr_candidate_t *best = &IFMA_CANDIDATES[0];
    double best_rate = -1.0;

    for (int i = 0; i < NUM_IFMA_CANDS; i++) {
        bn_to_r52(X52, bnX52);
        IFMA_CANDIDATES[i].fn(X52, N52, inv52, chk);
        r52_to_bn(y, X52);
        BN_mod_mul(y, y, bnR52inv, N, ctx);
        if (BN_cmp(y, ref) != 0) {
            if (verbose) printf("  %-20s | FAIL correctness\n", IFMA_CANDIDATES[i].name);
            continue;
        }
        IFMA_CANDIDATES[i].fn(X52, N52, inv52, 20000);
        double t0 = now_sec();
        IFMA_CANDIDATES[i].fn(X52, N52, inv52, bench);
        double dt = now_sec() - t0;
        double ms = (bench / dt) / 1e6;
        if (verbose) printf("  %-20s | PASS | %.3f M/s (%.2f ns)\n", IFMA_CANDIDATES[i].name, ms, 1000.0 / ms);
        if (ms > best_rate) {
            best_rate = ms;
            best = &IFMA_CANDIDATES[i];
        }
    }
    if (out_best_ms) *out_best_ms = best_rate;
    BN_free(ref); BN_free(bnR52); BN_free(bnR52inv); BN_free(bnX52); BN_free(y);
    return best;
}
#endif

/* =========================================================================
 * Multi-Core Pthread Adaptive Pippenger Prover (Lazy-Bitmap + Hardware divq)
 * ========================================================================= */
static inline int cmp256(const uint64_t r[4], const uint64_t l[4]) {
    if (r[3] != l[3]) return r[3] > l[3] ? 1 : -1;
    if (r[2] != l[2]) return r[2] > l[2] ? 1 : -1;
    if (r[1] != l[1]) return r[1] > l[1] ? 1 : -1;
    if (r[0] != l[0]) return r[0] > l[0] ? 1 : -1;
    return 0;
}

#if !defined(__x86_64__)
static inline void sub256(uint64_t r[4], const uint64_t l[4]) {
    uint64_t bw = 0;
    for (int i = 0; i < 4; i++) {
        __uint128_t d = (__uint128_t)r[i] - l[i] - bw;
        r[i] = (uint64_t)d;
        bw = (d >> 127) & 1;
    }
}
#endif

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
#if defined(__x86_64__)
    uint64_t s0 = r[0] << wbits;
    uint64_t s1 = (r[1] << wbits) | (r[0] >> (64 - wbits));
    uint64_t s2 = (r[2] << wbits) | (r[1] >> (64 - wbits));
    uint64_t s3 = (r[3] << wbits) | (r[2] >> (64 - wbits));
    uint64_t s4 = r[3] >> (64 - wbits);

    uint64_t lo = s3, hi = s4, rem_ignore;
    __asm__("divq %[d]" : "+a"(lo), "=d"(rem_ignore) : "d"(hi), [d]"r"(l[3]) : "cc");
    uint64_t q = lo;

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
#else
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
#endif
}

/* Minimize total Pippenger muls: D * (M + 2 * 2^w) where D = ceil(BLOCK_SIZE / w) */
static uint32_t choose_pip_w(uint64_t M) {
    uint32_t best_w = 2;
    double best_cost = 1e30;
    for (uint32_t w = 2; w <= MAX_PIP_W; w++) {
        uint64_t buckets = 1ULL << w;
        if (buckets > M * 4 && w > 2) break;
        double d = (double)((BLOCK_SIZE + w - 1) / w);
        double cost = d * ((double)M + 2.0 * (double)buckets);
        if (cost < best_cost * 0.995) {
            best_cost = cost;
            best_w = w;
        }
    }
    return best_w;
}

typedef struct {
    atomic_uint next_d;
    uint32_t D, w, w0, num_buckets;
    uint64_t M;
    int bg_mode;
    uint64_t l_u64[4], l_inv;
    uint64_t (*rem_base)[4];
    uint64_t (*pow2_mont)[4];
#if defined(__x86_64__)
    int use_ifma;
    uint64_t (*C52)[40];
    uint64_t (*D_acc52)[40];
    const uint64_t *N52;
    const uint64_t *one52;
    uint64_t inv52;
#endif
    BN_MONT_CTX *mont;
    BIGNUM **C_bn;
    BIGNUM *one_m;
    BIGNUM **D_acc_bn;
} prover_shared_t;

static void *prover_worker(void *arg) {
    prover_shared_t *S = (prover_shared_t *)arg;
    if (S->bg_mode) {
        struct sched_param sp = {0};
        sched_setscheduler(0, SCHED_OTHER, &sp);
    }
#if defined(__x86_64__)
    if (S->use_ifma) {
        size_t bsize = sizeof(uint64_t[40]) * (size_t)S->num_buckets;
        bsize = (bsize + 4095) & ~4095ULL;
        uint64_t (*buckets)[40] = xalloc_aligned(4096, bsize);
        uint8_t *used = calloc(S->num_buckets, 1);
        madvise(buckets, bsize, MADV_HUGEPAGE);

        uint32_t d;
        while ((d = atomic_fetch_add_explicit(&S->next_d, 1, memory_order_relaxed)) < S->D) {
            memset(used, 0, S->num_buckets);
            uint32_t win_bits = (d == 0) ? S->w0 : S->w;
            uint64_t k = 0;
            for (; k + 8 <= S->M; k += 8) {
                uint32_t u[8];
                for (int j = 0; j < 8; j++) {
                    uint64_t r_u64[4];
                    mont_mul256(r_u64, S->rem_base[k + j], S->pow2_mont[d], S->l_u64, S->l_inv);
                    u[j] = next_bucket_w(r_u64, S->l_u64, win_bits);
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
                uint32_t u = next_bucket_w(r_u64, S->l_u64, win_bits);
                if (u > 0) {
                    if (!used[u]) {
                        memcpy(buckets[u], S->C52[k], 40 * sizeof(uint64_t));
                        used[u] = 1;
                    } else {
                        ifma_mul_mem(buckets[u], S->C52[k], buckets[u], S->N52, S->inv52);
                    }
                }
            }
            uint64_t running[40] __attribute__((aligned(64)));
            uint64_t dsum[40] __attribute__((aligned(64)));
            memcpy(running, S->one52, 40 * sizeof(uint64_t));
            memcpy(dsum, S->one52, 40 * sizeof(uint64_t));
            int has_run = 0;
            for (int32_t v = (int32_t)S->num_buckets - 1; v >= 1; v--) {
                if (used[v]) {
                    if (!has_run) {
                        memcpy(running, buckets[v], 40 * sizeof(uint64_t));
                        has_run = 1;
                    } else {
                        ifma_mul_mem(running, buckets[v], running, S->N52, S->inv52);
                    }
                }
                if (has_run) {
                    ifma_mul_mem(dsum, running, dsum, S->N52, S->inv52);
                }
            }
            memcpy(S->D_acc52[d], dsum, 40 * sizeof(uint64_t));
        }
        free(used);
        free(buckets);
        return NULL;
    }
#endif
    BN_CTX *pctx = BN_CTX_new();
    BIGNUM **buckets = malloc(sizeof(BIGNUM *) * S->num_buckets);
    for (uint32_t v = 1; v < S->num_buckets; v++) buckets[v] = BN_new();
    uint32_t d;
    while ((d = atomic_fetch_add_explicit(&S->next_d, 1, memory_order_relaxed)) < S->D) {
        for (uint32_t v = 1; v < S->num_buckets; v++) BN_copy(buckets[v], S->one_m);
        uint32_t win_bits = (d == 0) ? S->w0 : S->w;
        for (uint64_t k = 0; k < S->M; k++) {
            uint64_t r_u64[4];
            mont_mul256(r_u64, S->rem_base[k], S->pow2_mont[d], S->l_u64, S->l_inv);
            uint32_t u = next_bucket_w(r_u64, S->l_u64, win_bits);
            if (u > 0) BN_mod_mul_montgomery(buckets[u], buckets[u], S->C_bn[k], S->mont, pctx);
        }
        BIGNUM *running = BN_dup(S->one_m), *dsum = BN_dup(S->one_m);
        for (int32_t v = (int32_t)S->num_buckets - 1; v >= 1; v--) {
            BN_mod_mul_montgomery(running, running, buckets[v], S->mont, pctx);
            BN_mod_mul_montgomery(dsum, dsum, running, S->mont, pctx);
        }
        S->D_acc_bn[d] = dsum;
        BN_free(running);
    }
    for (uint32_t v = 1; v < S->num_buckets; v++) BN_free(buckets[v]);
    free(buckets);
    BN_CTX_free(pctx);
    return NULL;
}

static void generate_proof_pippenger(BIGNUM *pi_out, const BIGNUM *N, BN_MONT_CTX *mont,
                                     const char *sN, const char *sx, const char *sy,
                                     int use_ifma, uint64_t (*C52)[40], const uint64_t N52[48],
                                     uint64_t inv52, const uint64_t one52[40],
                                     const BIGNUM *bnR52inv, BIGNUM **C_bn, uint64_t M,
                                     int ncpus, const cpu_set_t *worker_set, BN_CTX *ctx) {
    (void)N; (void)use_ifma; (void)C52; (void)N52; (void)inv52; (void)one52; (void)bnR52inv;
    if (worker_set) {
        struct sched_param sp = {0};
        sched_setscheduler(0, SCHED_OTHER, &sp);
        sched_setaffinity(0, sizeof(*worker_set), worker_set);
    } else {
        cpu_set_t full_set;
        CPU_ZERO(&full_set);
        for (int c = 0; c < ncpus && c < CPU_SETSIZE; c++) CPU_SET(c, &full_set);
        sched_setaffinity(0, sizeof(full_set), &full_set);
    }

    uint32_t w = choose_pip_w(M);
    uint32_t num_buckets = 1U << w;
    uint32_t D = (uint32_t)((BLOCK_SIZE + w - 1) / w);
    uint32_t w0 = (uint32_t)(BLOCK_SIZE - (uint64_t)(D - 1) * w);

    uint64_t T = M * BLOCK_SIZE;
    BIGNUM *l_bn = BN_new(), *two = BN_new(), *exp_b = BN_new(), *step_b = BN_new(), *R256 = BN_new();
    derive_challenge_prime(l_bn, sN, sx, sy, T, ctx);

    prover_shared_t S;
    memset(&S, 0, sizeof(S));
    atomic_init(&S.next_d, 0);
    S.D = D; S.w = w; S.w0 = w0; S.num_buckets = num_buckets; S.M = M;
    S.bg_mode = (worker_set != NULL);
    BN_bn2lebinpad(l_bn, (unsigned char *)S.l_u64, 32);
    S.l_inv = mont_inv64(S.l_u64[0]);

    BN_set_word(two, 2);
    BN_set_word(exp_b, BLOCK_SIZE);
    BN_mod_exp(step_b, two, exp_b, l_bn, ctx);

    BN_set_bit(R256, 256);
    BN_nnmod(R256, R256, l_bn, ctx);
    BIGNUM *step_bm = BN_new();
    BN_mod_mul(step_bm, step_b, R256, l_bn, ctx);
    uint64_t cur_m[4] = {0}, step_m[4] = {0};
    BN_bn2lebinpad(R256, (unsigned char *)cur_m, 32);
    BN_bn2lebinpad(step_bm, (unsigned char *)step_m, 32);
    BN_free(step_bm);

    /* rem_base[k] in Montgomery form (R256) x pow2_mont[d] (standard) => mont_mul256 yields exact standard residue */
    S.rem_base = xalloc_aligned(64, sizeof(uint64_t[4]) * (size_t)M);
    for (int64_t k = (int64_t)M - 1; k >= 0; k--) {
        memcpy(S.rem_base[k], cur_m, 32);
        if (k > 0) mont_mul256(cur_m, cur_m, step_m, S.l_u64, S.l_inv);
    }

    S.pow2_mont = xalloc_aligned(64, sizeof(uint64_t[4]) * (size_t)D);
    BIGNUM *p2 = BN_new();
    for (uint32_t d = 0; d < D; d++) {
        uint32_t bit_offset = (d == 0) ? 0 : (w0 + (d - 1) * w);
        BN_set_word(exp_b, bit_offset);
        BN_mod_exp(p2, two, exp_b, l_bn, ctx);
        BN_bn2lebinpad(p2, (unsigned char *)S.pow2_mont[d], 32);
    }

    S.mont = mont; S.C_bn = C_bn;
    S.one_m = BN_new(); BN_one(S.one_m); BN_to_montgomery(S.one_m, S.one_m, mont, ctx);
    S.D_acc_bn = NULL;
#if defined(__x86_64__)
    S.use_ifma = use_ifma;
    S.C52 = C52; S.N52 = N52; S.inv52 = inv52; S.one52 = one52;
    if (use_ifma) S.D_acc52 = xalloc_aligned(64, sizeof(uint64_t[40]) * (size_t)D);
    else
#endif
        S.D_acc_bn = malloc(sizeof(BIGNUM *) * (size_t)D);

    pthread_t *tids = malloc(sizeof(pthread_t) * (size_t)ncpus);
    for (int t = 1; t < ncpus; t++) pthread_create(&tids[t], NULL, prover_worker, &S);
    prover_worker(&S);
    for (int t = 1; t < ncpus; t++) pthread_join(tids[t], NULL);
    free(tids);

#if defined(__x86_64__)
    if (use_ifma) {
        uint64_t pi52[48] __attribute__((aligned(64))) = {0};
        memcpy(pi52, S.D_acc52[0], 40 * sizeof(uint64_t));
        for (uint32_t d = 1; d < D; d++) {
            for (uint32_t s = 0; s < w; s++) ifma_mul_mem(pi52, pi52, pi52, N52, inv52);
            ifma_mul_mem(pi52, pi52, S.D_acc52[d], N52, inv52);
        }
        r52_to_bn(pi_out, pi52);
        BN_mod_mul(pi_out, pi_out, bnR52inv, N, ctx);
        free(S.D_acc52);
    } else
#endif
    {
        BIGNUM *pi_m = BN_dup(S.D_acc_bn[0]);
        BN_free(S.D_acc_bn[0]);
        for (uint32_t d = 1; d < D; d++) {
            for (uint32_t s = 0; s < w; s++) BN_mod_mul_montgomery(pi_m, pi_m, pi_m, mont, ctx);
            BN_mod_mul_montgomery(pi_m, pi_m, S.D_acc_bn[d], mont, ctx);
            BN_free(S.D_acc_bn[d]);
        }
        BN_from_montgomery(pi_out, pi_m, mont, ctx);
        BN_free(pi_m);
        free(S.D_acc_bn);
    }

    BN_free(S.one_m);
    free(S.pow2_mont);
    free(S.rem_base);
    BN_free(p2); BN_free(R256);
    BN_free(step_b); BN_free(exp_b); BN_free(two); BN_free(l_bn);
}

#if defined(__x86_64__)
typedef struct {
    const uint64_t *N52;
    const uint64_t *seed52;
    uint64_t inv52;
    atomic_uint_fast64_t ops;
    double stop_sec;
} cal_ifma_t;

static void *cal_ifma_worker(void *arg) {
    cal_ifma_t *C = (cal_ifma_t *)arg;
    /* Match real prover memory footprint & next_bucket_w work per mul */
    const uint32_t nb = 16384;
    size_t bsz = sizeof(uint64_t[40]) * nb;
    uint64_t (*bkts)[40] = xalloc_aligned(4096, bsz);
    for (uint32_t i = 0; i < nb; i++) memcpy(bkts[i], C->seed52, sizeof(uint64_t[40]));
    uint64_t l[4] = {1, 0, 0, (1ULL << 63) | 12345ULL};
    uint64_t r[4] = {0x123456789abcdef1ULL, 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, 0x4ULL};
    uint64_t local = 0, idx = 1;
    while (now_sec() < C->stop_sec) {
        for (int i = 0; i < 512; i++) {
            uint32_t u = next_bucket_w(r, l, 14) & (nb - 1);
            ifma_mul_mem(bkts[u], bkts[(idx++) & (nb - 1)], bkts[u], C->N52, C->inv52);
        }
        local += 512;
    }
    free(bkts);
    atomic_fetch_add(&C->ops, local);
    return NULL;
}
#endif

typedef struct {
    BN_MONT_CTX *mont;
    const BIGNUM *seed_m;
    atomic_uint_fast64_t ops;
    double stop_sec;
} cal_bn_t;

static void *cal_bn_worker(void *arg) {
    cal_bn_t *C = (cal_bn_t *)arg;
    BN_CTX *pctx = BN_CTX_new();
    BIGNUM *a = BN_dup(C->seed_m), *b = BN_dup(C->seed_m);
    uint64_t local = 0;
    while (now_sec() < C->stop_sec) {
        for (int i = 0; i < 1000; i++) BN_mod_mul_montgomery(a, a, b, C->mont, pctx);
        local += 1000;
    }
    atomic_fetch_add(&C->ops, local);
    BN_free(a); BN_free(b); BN_CTX_free(pctx);
    return NULL;
}

static void cmd_bench(void) {
    char sN[MOD_HEX + 1], sx0[MOD_HEX + 1];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("genesis.json", "x0", sx0, sizeof(sx0))) {
        fprintf(stderr, "Missing genesis.json\n");
        exit(1);
    }
    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *x0 = NULL;
    BN_hex2bn(&N, sN);
    BN_hex2bn(&x0, sx0);

    cpu_set_t set0;
    CPU_ZERO(&set0);
    CPU_SET(0, &set0);
    sched_setaffinity(0, sizeof(set0), &set0);

#if defined(__x86_64__)
    if (__builtin_cpu_supports("avx512ifma")) {
        uint64_t N52[48] __attribute__((aligned(64))) = {0};
        bn_to_r52(N52, N);
        uint64_t inv52 = mont_inv64(N52[0]) & MASK52;
        double best_ms = 0.0;
        const sqr_candidate_t *best = select_best_ifma_kernel("auto", N, x0, N52, inv52, ctx, &best_ms, 1);
        printf("BEST_KERNEL=%s BEST_MS=%.4f\n", best->name, best_ms);
        BN_free(N); BN_free(x0); BN_CTX_free(ctx);
        return;
    }
#endif
    BN_MONT_CTX *mont = BN_MONT_CTX_new();
    BN_MONT_CTX_set(mont, N, ctx);
    BIGNUM *ym = BN_dup(x0);
    BN_to_montgomery(ym, ym, mont, ctx);
    double t0 = now_sec();
    for (int i = 0; i < 50000; i++) BN_mod_mul_montgomery(ym, ym, ym, mont, ctx);
    double dt = now_sec() - t0;
    double ms = (50000.0 / dt) / 1e6;
    printf("  OpenSSL-BN-MONT      | PASS | %.3f M/s (%.2f ns)\n", ms, 1000.0 / ms);
    printf("BEST_KERNEL=openssl_bn_mont BEST_MS=%.4f\n", ms);
    BN_free(ym); BN_MONT_CTX_free(mont); BN_free(N); BN_free(x0); BN_CTX_free(ctx);
}

static int build_bg_prover_set(int ncpus, cpu_set_t *bg_set) {
    cpu_set_t sib0;
    CPU_ZERO(&sib0);
    CPU_SET(0, &sib0);
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r");
    if (f) {
        char buf[128] = {0};
        if (fgets(buf, sizeof(buf), f)) {
            char *p = buf;
            while (*p) {
                if (*p >= '0' && *p <= '9') {
                    int a = (int)strtol(p, &p, 10), b = a;
                    if (*p == '-') {
                        p++;
                        b = (int)strtol(p, &p, 10);
                    }
                    for (int c = a; c <= b && c < CPU_SETSIZE; c++) CPU_SET(c, &sib0);
                } else {
                    p++;
                }
            }
        }
        fclose(f);
    }
    CPU_ZERO(bg_set);
    int cnt = 0;
    for (int c = 0; c < ncpus && c < CPU_SETSIZE; c++) {
        if (!CPU_ISSET(c, &sib0)) {
            CPU_SET(c, bg_set);
            cnt++;
        }
    }
    return cnt;
}

static int write_verified_epoch(const BIGNUM *N, const BIGNUM *x_start, const BIGNUM *y_std,
                                const BIGNUM *pi, const char *sN, const char *sx,
                                const char *sy, uint64_t T_window, uint64_t T_total,
                                BN_CTX *ctx) {
    if (!verify_proof_internal(N, x_start, y_std, pi, sN, sx, sy, T_window, ctx)) {
        fprintf(stderr, "ERROR: Internal proof verification failed (transient fault); aborting state write.\n");
        return 0;
    }
    char spi[MOD_HEX + 1];
    bn_to_hex512(spi, pi);
    FILE *fs = fopen("state.json.tmp", "w");
    if (!fs) { perror("fopen state.json.tmp"); exit(1); }
    fprintf(fs, "{\n  \"T_total\": %llu,\n  \"T_window\": %llu,\n  \"x_start\": \"%s\",\n  \"y\": \"%s\",\n  \"pi\": \"%s\"\n}\n",
            (unsigned long long)T_total, (unsigned long long)T_window, sx, sy, spi);
    fflush(fs);
    fsync(fileno(fs));
    fclose(fs);
    if (rename("state.json.tmp", "state.json") != 0) { perror("rename state.json"); exit(1); }

    uint8_t y_bin[MOD_BYTES], pi_bin[MOD_BYTES];
    BN_bn2binpad(y_std, y_bin, MOD_BYTES);
    BN_bn2binpad(pi, pi_bin, MOD_BYTES);
    FILE *fe = fopen("epoch.bin", "ab");
    if (!fe) { perror("fopen epoch.bin"); exit(1); }
    fwrite(&T_total, sizeof(uint64_t), 1, fe);
    fwrite(y_bin, 1, MOD_BYTES, fe);
    fwrite(pi_bin, 1, MOD_BYTES, fe);
    fflush(fe);
    fsync(fileno(fe));
    fclose(fe);
    return 1;
}

typedef struct {
    pthread_t tid;
    int active;
    int ok;
    const BIGNUM *N;
    BN_MONT_CTX *mont;
    const char *sN;
    char sx[MOD_HEX + 1];
    char sy[MOD_HEX + 1];
    BIGNUM *x_sub;
    BIGNUM *y_sub;
    uint64_t T_window;
    uint64_t T_total;
    uint64_t M;
    int use_ifma;
    int bg_threads;
    cpu_set_t bg_set;
    uint64_t (*C52)[40];
    const uint64_t *N52;
    uint64_t inv52;
    const uint64_t *one52;
    const BIGNUM *bnR52inv;
    BIGNUM **C_bn;
    double prove_dt;
} bg_prove_job_t;

static void *bg_prove_worker(void *arg) {
    bg_prove_job_t *J = (bg_prove_job_t *)arg;
    struct sched_param sp = {0};
    sched_setscheduler(0, SCHED_OTHER, &sp);
    double t0 = now_sec();
    BN_CTX *bctx = BN_CTX_new();
    BIGNUM *pi = BN_new();
    generate_proof_pippenger(pi, J->N, J->mont, J->sN, J->sx, J->sy,
                             J->use_ifma, J->C52, J->N52, J->inv52, J->one52,
                             J->bnR52inv, J->C_bn, J->M, J->bg_threads, &J->bg_set, bctx);
    J->ok = write_verified_epoch(J->N, J->x_sub, J->y_sub, pi, J->sN, J->sx, J->sy,
                                 J->T_window, J->T_total, bctx);
    J->prove_dt = now_sec() - t0;
    if (!J->use_ifma && J->C_bn) {
        for (uint64_t k = 0; k < J->M; k++) { BN_free(J->C_bn[k]); J->C_bn[k] = NULL; }
    }
    BN_free(pi);
    BN_free(J->x_sub);
    BN_free(J->y_sub);
    BN_CTX_free(bctx);
    return NULL;
}

static void cmd_step(double budget_seconds, const char *req_kernel) {
    double job_t0 = now_sec();

    char sN[MOD_HEX + 1], sx_prev[MOD_HEX + 1], sT[64];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("state.json", "y", sx_prev, sizeof(sx_prev)) ||
        !read_json_field("state.json", "T_total", sT, sizeof(sT))) {
        fprintf(stderr, "Missing genesis.json or state.json\n");
        exit(1);
    }

    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *x_start = NULL, *pi = BN_new();
    BN_hex2bn(&N, sN);
    BN_hex2bn(&x_start, sx_prev);

    int use_ifma = 0;
#if defined(__x86_64__)
    use_ifma = __builtin_cpu_supports("avx512ifma");
#endif

    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus < 1) ncpus = 1;

    (void)mlockall(MCL_CURRENT);

    cpu_set_t orig_set, set0, bg_set;
    CPU_ZERO(&orig_set);
    int has_orig_affinity = (sched_getaffinity(0, sizeof(orig_set), &orig_set) == 0);
    CPU_ZERO(&set0);
    CPU_SET(0, &set0);
    int bg_threads = build_bg_prover_set(ncpus, &bg_set);
    const char *bg_env = getenv("VDF_BG_THREADS");
    if (bg_env && atoi(bg_env) > 0 && atoi(bg_env) < bg_threads) {
        bg_threads = atoi(bg_env);
    }

    uint64_t N52[48] __attribute__((aligned(64))) = {0};
    uint64_t X52[48] __attribute__((aligned(64))) = {0};
    uint64_t one52[40] __attribute__((aligned(64))) = {0};
    uint64_t inv52 = 0;
    BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *bnOne = BN_new();
    BN_MONT_CTX *mont = BN_MONT_CTX_new();
    BN_MONT_CTX_set(mont, N, ctx);
    BIGNUM *y_mont = BN_dup(x_start);
    BN_to_montgomery(y_mont, y_mont, mont, ctx);

    const char *engine_name = "OpenSSL-BN-MONT";
    double prove_muls_per_sec = 1.0;

#if defined(__x86_64__)
    const sqr_candidate_t *sqr_best = NULL;
    if (use_ifma) {
        BN_set_bit(bnR52, 2080);
        BN_mod_inverse(bnR52inv, bnR52, N, ctx);
        BN_mod_mul(bnX52, x_start, bnR52, N, ctx);
        BN_nnmod(bnOne, bnR52, N, ctx);
        bn_to_r52(N52, N);
        bn_to_r52(X52, bnX52);
        {
            uint64_t one52_pad[48] __attribute__((aligned(64))) = {0};
            bn_to_r52(one52_pad, bnOne);
            memcpy(one52, one52_pad, sizeof(one52));
        }
        inv52 = mont_inv64(N52[0]) & MASK52;

        /* Calibrate multi-core IFMA prover throughput (~0.2s) */
        cal_ifma_t cal = { .N52 = N52, .seed52 = X52, .inv52 = inv52, .stop_sec = now_sec() + 0.20 };
        atomic_init(&cal.ops, 0);
        pthread_t *tids = malloc(sizeof(pthread_t) * (size_t)ncpus);
        for (int t = 1; t < ncpus; t++) pthread_create(&tids[t], NULL, cal_ifma_worker, &cal);
        cal_ifma_worker(&cal);
        for (int t = 1; t < ncpus; t++) pthread_join(tids[t], NULL);
        free(tids);
        prove_muls_per_sec = (double)atomic_load(&cal.ops) / 0.20;

        /* Pin to Core 0 before auto-selecting fastest IFMA squaring kernel */
        sched_setaffinity(0, sizeof(set0), &set0);
        sqr_best = select_best_ifma_kernel(req_kernel, N, x_start, N52, inv52, ctx, NULL, 0);
        engine_name = sqr_best->name;
    } else
#endif
    {
        (void)req_kernel;
        cal_bn_t cal = { .mont = mont, .seed_m = y_mont, .stop_sec = now_sec() + 0.20 };
        atomic_init(&cal.ops, 0);
        pthread_t *tids = malloc(sizeof(pthread_t) * (size_t)ncpus);
        for (int t = 1; t < ncpus; t++) pthread_create(&tids[t], NULL, cal_bn_worker, &cal);
        cal_bn_worker(&cal);
        for (int t = 1; t < ncpus; t++) pthread_join(tids[t], NULL);
        free(tids);
        prove_muls_per_sec = (double)atomic_load(&cal.ops) / 0.20;
        sched_setaffinity(0, sizeof(set0), &set0);
    }

    const char *sub_env = getenv("VDF_SUB_EPOCH_SEC");
    const double sub_epoch_sec = (sub_env && atof(sub_env) > 0.0) ? atof(sub_env) : 1800.0;
    int use_concurrent = ((budget_seconds >= 1200.0 || (sub_env && atof(sub_env) > 0.0)) && bg_threads > 0);
    int tail_cut_done = 0;
    size_t cap[2] = {65536, 65536};
    uint64_t (*C52_buf[2])[40] = {NULL, NULL};
    BIGNUM **C_bn_buf[2] = {NULL, NULL};
    int num_bufs = use_concurrent ? 2 : 1;
    for (int b = 0; b < num_bufs; b++) {
        if (use_ifma) {
            size_t csz = (sizeof(uint64_t[40]) * cap[b] + 4095) & ~4095ULL;
            C52_buf[b] = xalloc_aligned(4096, csz);
            madvise(C52_buf[b], csz, MADV_HUGEPAGE);
        } else {
            C_bn_buf[b] = calloc(cap[b], sizeof(BIGNUM *));
        }
    }

    uint64_t T_init = strtoull(sT, NULL, 10);
    uint64_t T_prev_sub = T_init;
    BIGNUM *x_sub = BN_dup(x_start);
    char sx_sub[MOD_HEX + 1];
    memcpy(sx_sub, sx_prev, sizeof(sx_sub));

    bg_prove_job_t bg_job;
    memset(&bg_job, 0, sizeof(bg_job));

    int cur_buf = 0;
    uint64_t M = 0, sub_epochs = 0, total_steps = 0;
    BIGNUM *y_std = BN_new();
    double sqr_t0 = now_sec(), sub_t0 = sqr_t0;

    while (1) {
        if (M == cap[cur_buf]) {
            size_t new_cap = cap[cur_buf] * 2;
            if (use_ifma) {
                size_t new_sz = (sizeof(uint64_t[40]) * new_cap + 4095) & ~4095ULL;
                uint64_t (*nc)[40] = xalloc_aligned(4096, new_sz);
                madvise(nc, new_sz, MADV_HUGEPAGE);
                memcpy(nc, C52_buf[cur_buf], sizeof(uint64_t[40]) * cap[cur_buf]);
                free(C52_buf[cur_buf]);
                C52_buf[cur_buf] = nc;
            } else {
                C_bn_buf[cur_buf] = realloc(C_bn_buf[cur_buf], sizeof(BIGNUM *) * new_cap);
            }
            cap[cur_buf] = new_cap;
        }

        if (use_ifma) {
            memcpy(C52_buf[cur_buf][M++], X52, 40 * sizeof(uint64_t));
#if defined(__x86_64__)
            sqr_best->fn(X52, N52, inv52, BLOCK_SIZE);
#endif
        } else {
            C_bn_buf[cur_buf][M++] = BN_dup(y_mont);
            for (uint64_t i = 0; i < BLOCK_SIZE; i++) {
                BN_mod_mul_montgomery(y_mont, y_mont, y_mont, mont, ctx);
            }
        }

        double now = now_sec();
        double total_elapsed = now - job_t0;
        double sub_elapsed = now - sub_t0;
        uint32_t w_est = choose_pip_w(M);
        uint32_t d_est = (uint32_t)((BLOCK_SIZE + w_est - 1) / w_est);
        double est_proof_muls = (double)d_est * ((double)M + 1.5 * (double)(1U << w_est));
        double pad_sec = (budget_seconds >= 300.0) ? 15.0 : 1.5;
        double est_proof_sec = (est_proof_muls / prove_muls_per_sec) * 1.20 + pad_sec;
        if (total_elapsed + est_proof_sec >= budget_seconds) break;

        double min_rem = (budget_seconds >= 1200.0) ? 30.0 : 3.0;
        double rem_sec = budget_seconds - total_elapsed;
        int want_tail_cut = (budget_seconds >= 1200.0 && !tail_cut_done && rem_sec <= 240.0 && rem_sec > min_rem && sub_elapsed >= 120.0);
        if (use_concurrent && (sub_elapsed >= sub_epoch_sec || want_tail_cut) && rem_sec > min_rem) {
            if (want_tail_cut) tail_cut_done = 1;
            if (bg_job.active) {
                pthread_join(bg_job.tid, NULL);
                bg_job.active = 0;
                if (!bg_job.ok) exit(2);
            }
            uint64_t T_sub = M * BLOCK_SIZE;
            uint64_t T_total_sub = T_prev_sub + T_sub;
            total_steps += T_sub;
#if defined(__x86_64__)
            if (use_ifma) {
                r52_to_bn(y_std, X52);
                BN_mod_mul(y_std, y_std, bnR52inv, N, ctx);
            } else
#endif
            {
                BN_from_montgomery(y_std, y_mont, mont, ctx);
            }
            char sy_sub[MOD_HEX + 1];
            bn_to_hex512(sy_sub, y_std);

            memset(&bg_job, 0, sizeof(bg_job));
            bg_job.active = 1;
            bg_job.N = N;
            bg_job.mont = mont;
            bg_job.sN = sN;
            memcpy(bg_job.sx, sx_sub, sizeof(bg_job.sx));
            memcpy(bg_job.sy, sy_sub, sizeof(bg_job.sy));
            bg_job.x_sub = x_sub; /* ownership transferred to bg_job */
            bg_job.y_sub = BN_dup(y_std);
            bg_job.T_window = T_sub;
            bg_job.T_total = T_total_sub;
            bg_job.M = M;
            bg_job.use_ifma = use_ifma;
            bg_job.bg_threads = bg_threads;
            bg_job.bg_set = bg_set;
            bg_job.C52 = C52_buf[cur_buf];
            bg_job.N52 = N52;
            bg_job.inv52 = inv52;
            bg_job.one52 = one52;
            bg_job.bnR52inv = bnR52inv;
            bg_job.C_bn = C_bn_buf[cur_buf];

            pthread_create(&bg_job.tid, NULL, bg_prove_worker, &bg_job);

            sub_epochs++;
            cur_buf ^= 1;
            M = 0;
            sub_t0 = now_sec();
            T_prev_sub = T_total_sub;
            x_sub = BN_dup(y_std);
            memcpy(sx_sub, sy_sub, sizeof(sx_sub));
        }
    }
    double sqr_dt = now_sec() - sqr_t0;

    if (bg_job.active) {
        pthread_join(bg_job.tid, NULL);
        bg_job.active = 0;
        if (!bg_job.ok) exit(2);
    }

    if (has_orig_affinity) {
        sched_setaffinity(0, sizeof(orig_set), &orig_set);
    }

    uint64_t T_window = M * BLOCK_SIZE;
    uint64_t T_total = T_prev_sub + T_window;
    total_steps += T_window;

#if defined(__x86_64__)
    if (use_ifma) {
        r52_to_bn(y_std, X52);
        BN_mod_mul(y_std, y_std, bnR52inv, N, ctx);
    } else
#endif
    {
        BN_from_montgomery(y_std, y_mont, mont, ctx);
    }

    char sy_new[MOD_HEX + 1];
    bn_to_hex512(sy_new, y_std);

    double pr_t0 = now_sec();
    generate_proof_pippenger(pi, N, mont, sN, sx_sub, sy_new, use_ifma, C52_buf[cur_buf], N52,
                             inv52, one52, bnR52inv, C_bn_buf[cur_buf], M, ncpus, NULL, ctx);
    double pr_dt = now_sec() - pr_t0;

    if (!write_verified_epoch(N, x_sub, y_std, pi, sN, sx_sub, sy_new, T_window, T_total, ctx)) {
        exit(2);
    }
    sub_epochs++;

    printf("Engine: %s | Threads: %d (bg=%d) | Sub-epochs: %llu | Steps: %llu (%.2f M/s) | Sqr: %.1fs | Final Proof: %.2fs (w=%u)\n",
           engine_name, ncpus, bg_threads, (unsigned long long)sub_epochs,
           (unsigned long long)total_steps, (total_steps / sqr_dt) / 1e6,
           sqr_dt, pr_dt, choose_pip_w(M));

    for (int b = 0; b < num_bufs; b++) {
        if (use_ifma) {
            free(C52_buf[b]);
        } else if (C_bn_buf[b]) {
            if (b == cur_buf) {
                for (uint64_t k = 0; k < M; k++) BN_free(C_bn_buf[b][k]);
            }
            free(C_bn_buf[b]);
        }
    }
    BN_free(x_sub);
    BN_free(bnOne); BN_free(bnX52); BN_free(bnR52inv); BN_free(bnR52);
    BN_free(y_std); BN_free(y_mont); BN_free(pi); BN_free(x_start); BN_free(N);
    BN_MONT_CTX_free(mont); BN_CTX_free(ctx);
}

static int cmd_verify(void) {
    char sN[MOD_HEX + 1], sx[MOD_HEX + 1], sy[MOD_HEX + 1], spi[MOD_HEX + 1], sTw[64];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("state.json", "x_start", sx, sizeof(sx)) ||
        !read_json_field("state.json", "y", sy, sizeof(sy)) ||
        !read_json_field("state.json", "pi", spi, sizeof(spi)) ||
        !read_json_field("state.json", "T_window", sTw, sizeof(sTw))) return 1;

    uint64_t T = strtoull(sTw, NULL, 10);
    if (T == 0) return 0;

    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *x = NULL, *y = NULL, *pi = NULL;
    BN_hex2bn(&N, sN);
    BN_hex2bn(&x, sx);
    BN_hex2bn(&y, sy);
    BN_hex2bn(&pi, spi);

    int ok = verify_proof_internal(N, x, y, pi, sN, sx, sy, T, ctx);
    printf(ok ? "VALID\n" : "INVALID\n");

    BN_free(N); BN_free(x); BN_free(y); BN_free(pi); BN_CTX_free(ctx);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "init") == 0) {
        cmd_init(argc >= 3 ? argv[2] : "github-vdf-v1");
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        cmd_bench();
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "step") == 0) {
        cmd_step(atof(argv[2]), argc >= 4 ? argv[3] : "auto");
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "verify") == 0) {
        return cmd_verify();
    }
    if (argc >= 2 && strcmp(argv[1], "bench-prover") == 0) {
        char sN[MOD_HEX + 1], sx0[MOD_HEX + 1];
        if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
            !read_json_field("genesis.json", "x0", sx0, sizeof(sx0))) return 1;
        uint64_t M_test = (argc >= 3 && atoll(argv[2]) > 0) ? (uint64_t)atoll(argv[2]) : 16384ULL;
        BN_CTX *ctx = BN_CTX_new();
        BIGNUM *N = NULL, *x0 = NULL;
        BN_hex2bn(&N, sN); BN_hex2bn(&x0, sx0);
        BN_MONT_CTX *mont = BN_MONT_CTX_new();
        BN_MONT_CTX_set(mont, N, ctx);
        int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
        if (ncpus < 1) ncpus = 1;
        int use_ifma = 0;
#if defined(__x86_64__)
        use_ifma = __builtin_cpu_supports("avx512ifma");
#endif
        uint64_t N52[48] __attribute__((aligned(64))) = {0}, one52[40] __attribute__((aligned(64))) = {0};
        uint64_t inv52 = 0;
        BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new(), *bnOne = BN_new();
        uint64_t (*C52)[40] = NULL;
        BIGNUM **C_bn = NULL;
        BIGNUM *y = BN_dup(x0);
#if defined(__x86_64__)
        if (use_ifma) {
            uint64_t X52[48] __attribute__((aligned(64))) = {0};
            BN_set_bit(bnR52, 2080);
            BN_mod_inverse(bnR52inv, bnR52, N, ctx);
            BN_mod_mul(bnX52, x0, bnR52, N, ctx);
            BN_nnmod(bnOne, bnR52, N, ctx);
            bn_to_r52(N52, N); bn_to_r52(X52, bnX52);
            uint64_t o[48] __attribute__((aligned(64))) = {0};
            bn_to_r52(o, bnOne); memcpy(one52, o, sizeof(one52));
            inv52 = mont_inv64(N52[0]) & MASK52;
            C52 = xalloc_aligned(4096, sizeof(uint64_t[40]) * M_test);
            const sqr_candidate_t *best = select_best_ifma_kernel("auto", N, x0, N52, inv52, ctx, NULL, 0);
            for (uint64_t k = 0; k < M_test; k++) {
                memcpy(C52[k], X52, 40 * sizeof(uint64_t));
                best->fn(X52, N52, inv52, BLOCK_SIZE);
            }
            r52_to_bn(y, X52);
            BN_mod_mul(y, y, bnR52inv, N, ctx);
        } else
#else
        (void)use_ifma;
#endif
        {
            C_bn = malloc(sizeof(BIGNUM *) * M_test);
            BIGNUM *ym = BN_dup(x0);
            BN_to_montgomery(ym, ym, mont, ctx);
            for (uint64_t k = 0; k < M_test; k++) {
                C_bn[k] = BN_dup(ym);
                for (uint64_t i = 0; i < BLOCK_SIZE; i++) BN_mod_mul_montgomery(ym, ym, ym, mont, ctx);
            }
            BN_from_montgomery(y, ym, mont, ctx);
            BN_free(ym);
        }
        char sy[MOD_HEX + 1];
        bn_to_hex512(sy, y);
        BIGNUM *pi = BN_new();
        double t0 = now_sec();
        generate_proof_pippenger(pi, N, mont, sN, sx0, sy, use_ifma, C52, N52, inv52, one52, bnR52inv, C_bn, M_test, ncpus, NULL, ctx);
        double dt = now_sec() - t0;
        int ok = verify_proof_internal(N, x0, y, pi, sN, sx0, sy, M_test * BLOCK_SIZE, ctx);
        printf("bench-prover M=%llu threads=%d w=%u | %.3fs | %s\n",
               (unsigned long long)M_test, ncpus, choose_pip_w(M_test), dt, ok ? "VALID" : "INVALID");
        if (C52) free(C52);
        if (C_bn) { for (uint64_t k = 0; k < M_test; k++) BN_free(C_bn[k]); free(C_bn); }
        BN_free(pi); BN_free(y); BN_free(bnOne); BN_free(bnX52); BN_free(bnR52inv); BN_free(bnR52);
        BN_MONT_CTX_free(mont); BN_free(N); BN_free(x0); BN_CTX_free(ctx);
        return ok ? 0 : 1;
    }
    return 1;
}
