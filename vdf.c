// Compile: cc -O3 -march=native -flto -fopenmp vdf.c -lcrypto -o vdf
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

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#define MOD_BITS 2048
#define MOD_BYTES 256
#define MOD_HEX 512
#define BLOCK_SIZE 32768ULL
#define MAX_PIP_W 17
#define MAX_PIP_BUCKETS (1 << MAX_PIP_W)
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
    fprintf(fg, "{\n  \"algorithm\": \"Wesolowski-RSA-UFO-2048\",\n  \"seed\": \"%s\",\n  \"N\": \"%s\",\n  \"x0\": \"%s\"\n}\n",
            seed, sN, sx0);
    fclose(fg);

    FILE *fs = fopen("state.json", "w");
    fprintf(fs, "{\n  \"T_total\": 0,\n  \"T_window\": 0,\n  \"x_start\": \"%s\",\n  \"y\": \"%s\",\n  \"pi\": \"%0*d1\"\n}\n",
            sx0, sx0, MOD_HEX - 1, 0);
    fclose(fs);

    FILE *fe = fopen("epoch.bin", "wb");
    if (fe) fclose(fe);

    BN_free(N);
    BN_free(x0);
    BN_free(g);
    BN_CTX_free(ctx);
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
 * Zero-Load Register-Pinned AVX-512 IFMA Squaring Kernel (x86_64 Zen4/5/Xeon)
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
static void ifma_sqr_steps(uint64_t a[48], const uint64_t N[48], uint64_t inv52, uint64_t steps) {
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
#endif

/* =========================================================================
 * 4-Core OpenMP Adaptive Pippenger Bucket Prover (Zero-BN Remainder Math)
 * ========================================================================= */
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

static uint32_t choose_pip_w(uint64_t M) {
    uint32_t w = 2;
    while ((1ULL << (w + 1)) <= M && w < MAX_PIP_W) w++;
    return w;
}

static void generate_proof_pippenger(BIGNUM *pi_out, const BIGNUM *N, BN_MONT_CTX *mont,
                                     const char *sN, const char *sx, const char *sy,
                                     BIGNUM **C_mont, uint64_t M, BN_CTX *ctx) {
    int ncpus = (int)sysconf(_SC_NPROCESSORS_ONLN);
    cpu_set_t full_set;
    CPU_ZERO(&full_set);
    for (int c = 0; c < ncpus && c < CPU_SETSIZE; c++) CPU_SET(c, &full_set);
    sched_setaffinity(0, sizeof(full_set), &full_set);

    uint32_t w = choose_pip_w(M);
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

    /* Precompute rem_base[k] = 2^((M - 1 - k) * BLOCK_SIZE) mod l once in O(M) */
    uint64_t (*rem_base)[4] = malloc(sizeof(uint64_t[4]) * (size_t)M);
    BIGNUM *cur_r = BN_new();
    BN_one(cur_r);
    for (int64_t k = (int64_t)M - 1; k >= 0; k--) {
        BN_bn2lebinpad(cur_r, (unsigned char *)rem_base[k], 32);
        if (k > 0) BN_mod_mul(cur_r, cur_r, step_b, l_bn, ctx);
    }

    /* Precompute pow2_mont[d] = (2^bit_offset[d] * 2^256) mod l once in O(D) */
    BN_set_bit(R256, 256);
    BN_nnmod(R256, R256, l_bn, ctx);
    uint64_t (*pow2_mont)[4] = malloc(sizeof(uint64_t[4]) * (size_t)D);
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
                if (u > 0) {
                    BN_mod_mul_montgomery(buckets[u], buckets[u], C_mont[k], mont, pctx);
                }
            }

            BIGNUM *running = BN_dup(one_m);
            BIGNUM *dsum = BN_dup(one_m);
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
        for (uint32_t s = 0; s < w; s++) {
            BN_mod_mul_montgomery(pi_m, pi_m, pi_m, mont, ctx);
        }
        BN_mod_mul_montgomery(pi_m, pi_m, D_acc[d], mont, ctx);
        BN_free(D_acc[d]);
    }
    free(D_acc);
    free(pow2_mont);
    free(rem_base);

    BN_from_montgomery(pi_out, pi_m, mont, ctx);

    BN_free(pi_m);
    BN_free(one_m);
    BN_free(p2);
    BN_free(cur_r);
    BN_free(R256);
    BN_free(step_b);
    BN_free(exp_b);
    BN_free(two);
    BN_free(l_bn);
}

static void cmd_step(double budget_seconds) {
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

    BN_MONT_CTX *mont = BN_MONT_CTX_new();
    BN_MONT_CTX_set(mont, N, ctx);

    BIGNUM *y_mont = BN_dup(x_start);
    BN_to_montgomery(y_mont, y_mont, mont, ctx);

    int use_ifma = 0;
#if defined(__x86_64__)
    use_ifma = __builtin_cpu_supports("avx512ifma");
#endif

    int threads = omp_get_max_threads();
    double cal_t0 = now_sec();
    uint64_t cal_ops = 0;
    #pragma omp parallel reduction(+:cal_ops)
    {
        BN_CTX *pctx = BN_CTX_new();
        BIGNUM *a = BN_dup(y_mont), *b = BN_dup(y_mont);
        while (now_sec() - cal_t0 < 0.25) {
            for (int i = 0; i < 2000; i++) BN_mod_mul_montgomery(a, a, b, mont, pctx);
            cal_ops += 2000;
        }
        BN_free(a); BN_free(b); BN_CTX_free(pctx);
    }
    double prove_muls_per_sec = cal_ops / (now_sec() - cal_t0);

    cpu_set_t orig_set, set0;
    CPU_ZERO(&orig_set);
    int has_orig_affinity = (sched_getaffinity(0, sizeof(orig_set), &orig_set) == 0);
    CPU_ZERO(&set0);
    CPU_SET(0, &set0);
    sched_setaffinity(0, sizeof(set0), &set0);

    uint64_t T_prev = strtoull(sT, NULL, 10);
    size_t cap = 65536;
    BIGNUM **C = malloc(sizeof(BIGNUM *) * cap);
    uint64_t M = 0;

    BIGNUM *y_std = BN_new();

#if defined(__x86_64__)
    uint64_t N52[48] __attribute__((aligned(64))) = {0};
    uint64_t X52[48] __attribute__((aligned(64))) = {0};
    uint64_t inv52 = 0;
    BIGNUM *bnR52 = BN_new(), *bnR52inv = BN_new(), *bnX52 = BN_new();
    if (use_ifma) {
        BN_set_bit(bnR52, 2080);
        BN_mod_inverse(bnR52inv, bnR52, N, ctx);
        BN_mod_mul(bnX52, x_start, bnR52, N, ctx);
        bn_to_r52(N52, N);
        bn_to_r52(X52, bnX52);
        inv52 = mont_inv64(N52[0]) & MASK52;
    }
#endif

    double sqr_t0 = now_sec();
    while (1) {
        if (M == cap) {
            cap *= 2;
            C = realloc(C, sizeof(BIGNUM *) * cap);
        }
        C[M++] = BN_dup(y_mont);

#if defined(__x86_64__)
        if (use_ifma) {
            ifma_sqr_steps(X52, N52, inv52, BLOCK_SIZE);
            r52_to_bn(y_std, X52);
            BN_mod_mul(y_std, y_std, bnR52inv, N, ctx);
            BN_to_montgomery(y_mont, y_std, mont, ctx);
        } else
#endif
        {
            for (uint64_t i = 0; i < BLOCK_SIZE; i++) {
                BN_mod_mul_montgomery(y_mont, y_mont, y_mont, mont, ctx);
            }
        }

        double total_elapsed = now_sec() - job_t0;
        uint32_t w_est = choose_pip_w(M);
        uint32_t d_est = (uint32_t)((BLOCK_SIZE + w_est - 1) / w_est);
        double est_proof_muls = (double)d_est * ((double)M + 2.0 * (double)(1U << w_est));
        double est_proof_sec = (est_proof_muls / prove_muls_per_sec) * 1.5 + 10.0;
        if (total_elapsed + est_proof_sec >= budget_seconds) break;
    }
    double sqr_dt = now_sec() - sqr_t0;

    if (has_orig_affinity) {
        sched_setaffinity(0, sizeof(orig_set), &orig_set);
    }

    uint64_t T_window = M * BLOCK_SIZE;
    uint64_t T_total = T_prev + T_window;

    BN_from_montgomery(y_std, y_mont, mont, ctx);
    char sy_new[MOD_HEX + 1], spi[MOD_HEX + 1];
    bn_to_hex512(sy_new, y_std);

    double pr_t0 = now_sec();
    generate_proof_pippenger(pi, N, mont, sN, sx_prev, sy_new, C, M, ctx);
    double pr_dt = now_sec() - pr_t0;
    bn_to_hex512(spi, pi);

    printf("Engine: %s | Threads: %d | Steps: %llu (%.2f M/s) | Sqr: %.1fs | Proof: %.2fs\n",
           use_ifma ? "AVX512-IFMA-ZMM" : "OpenSSL-BN-MONT",
           threads, (unsigned long long)T_window, (T_window / sqr_dt) / 1e6, sqr_dt, pr_dt);

    FILE *fs = fopen("state.json", "w");
    if (!fs) { perror("fopen state.json"); exit(1); }
    fprintf(fs, "{\n  \"T_total\": %llu,\n  \"T_window\": %llu,\n  \"x_start\": \"%s\",\n  \"y\": \"%s\",\n  \"pi\": \"%s\"\n}\n",
            (unsigned long long)T_total, (unsigned long long)T_window, sx_prev, sy_new, spi);
    fclose(fs);

    uint8_t y_bin[MOD_BYTES], pi_bin[MOD_BYTES];
    BN_bn2binpad(y_std, y_bin, MOD_BYTES);
    BN_bn2binpad(pi, pi_bin, MOD_BYTES);
    FILE *fe = fopen("epoch.bin", "ab");
    if (!fe) { perror("fopen epoch.bin"); exit(1); }
    fwrite(&T_total, sizeof(uint64_t), 1, fe);
    fwrite(y_bin, 1, MOD_BYTES, fe);
    fwrite(pi_bin, 1, MOD_BYTES, fe);
    fclose(fe);

    for (uint64_t k = 0; k < M; k++) BN_free(C[k]);
    free(C);
#if defined(__x86_64__)
    BN_free(bnX52); BN_free(bnR52inv); BN_free(bnR52);
#endif
    BN_free(y_std);
    BN_free(y_mont);
    BN_free(pi);
    BN_free(x_start);
    BN_free(N);
    BN_MONT_CTX_free(mont);
    BN_CTX_free(ctx);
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
    BIGNUM *l = BN_new(), *r = BN_new(), *two = BN_new(), *exp = BN_new();
    BIGNUM *lhs = BN_new(), *rhs = BN_new();

    BN_hex2bn(&N, sN);
    BN_hex2bn(&x, sx);
    BN_hex2bn(&y, sy);
    BN_hex2bn(&pi, spi);

    derive_challenge_prime(l, sN, sx, sy, T, ctx);
    BN_set_word(two, 2);
    BN_set_word(exp, T);
    BN_mod_exp(r, two, exp, l, ctx);

    BN_mod_exp(lhs, pi, l, N, ctx);
    BN_mod_exp(rhs, x, r, N, ctx);
    BN_mod_mul(lhs, lhs, rhs, N, ctx);

    int ok = (BN_cmp(lhs, y) == 0);
    printf(ok ? "VALID\n" : "INVALID\n");

    BN_free(N); BN_free(x); BN_free(y); BN_free(pi);
    BN_free(l); BN_free(r); BN_free(two); BN_free(exp);
    BN_free(lhs); BN_free(rhs);
    BN_CTX_free(ctx);
    return ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "init") == 0) {
        cmd_init(argc >= 3 ? argv[2] : "github-vdf-v1");
        return 0;
    }
    if (argc >= 3 && strcmp(argv[1], "step") == 0) {
        cmd_step(atof(argv[2]));
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "verify") == 0) {
        return cmd_verify();
    }
    return 1;
}
