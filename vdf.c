// Compile: cc -O3 -march=native vdf.c -lcrypto -o vdf
#include <openssl/bn.h>
#include <openssl/evp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MOD_BITS 2048
#define MOD_BYTES 256
#define MOD_HEX 512
#define BLOCK_SIZE 250000ULL
#define WIN_BITS 6
#define WIN_SIZE (1 << WIN_BITS)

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

static int has_small_factor(const BIGNUM *N, BN_CTX *ctx) {
    BIGNUM *g = BN_new(), *p = BN_new();
    BN_set_word(p, 3);
    int found = 0;
    while (BN_get_word(p) < 1048576UL) {
        BN_gcd(g, N, p, ctx);
        if (!BN_is_one(g)) { found = 1; break; }
        BN_add_word(p, 2);
        while (!BN_check_prime(p, ctx, NULL)) BN_add_word(p, 2);
    }
    BN_free(g);
    BN_free(p);
    return found;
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
    while (has_small_factor(N, ctx)) BN_add_word(N, 2);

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
    fread(buf, 1, (size_t)sz, f);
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

static void generate_proof(BIGNUM *pi_out, const BIGNUM *N, BN_MONT_CTX *mont,
                           const char *sN, const char *sx, const char *sy,
                           BIGNUM **C_mont, uint64_t M, BN_CTX *ctx) {
    uint64_t T = M * BLOCK_SIZE;
    BIGNUM *l = BN_new();
    derive_challenge_prime(l, sN, sx, sy, T, ctx);

    uint64_t G = (M + WIN_BITS - 1) / WIN_BITS;
    BIGNUM *(*W)[WIN_SIZE] = malloc(sizeof(BIGNUM *[WIN_SIZE]) * (size_t)G);
    BIGNUM *one_m = BN_new();
    BN_one(one_m);
    BN_to_montgomery(one_m, one_m, mont, ctx);

    for (uint64_t g = 0; g < G; g++) {
        W[g][0] = BN_dup(one_m);
        for (int mask = 1; mask < WIN_SIZE; mask++) {
            int lsb = __builtin_ctz((unsigned)mask);
            int prev = mask ^ (1 << lsb);
            uint64_t k = g * WIN_BITS + (uint64_t)lsb;
            W[g][mask] = BN_new();
            if (k < M) {
                BN_mod_mul_montgomery(W[g][mask], W[g][prev], C_mont[k], mont, ctx);
            } else {
                BN_copy(W[g][mask], W[g][prev]);
            }
        }
    }

    BIGNUM **rem = malloc(sizeof(BIGNUM *) * (size_t)M);
    BIGNUM *two = BN_new(), *exp = BN_new();
    BN_set_word(two, 2);
    for (uint64_t k = 0; k < M; k++) {
        rem[k] = BN_new();
        uint64_t shift = (M - 1 - k) * BLOCK_SIZE;
        BN_set_word(exp, shift);
        BN_mod_exp(rem[k], two, exp, l, ctx);
    }

    BIGNUM *pi_m = BN_dup(one_m);
    for (uint64_t step = 0; step < BLOCK_SIZE; step++) {
        BN_mod_mul_montgomery(pi_m, pi_m, pi_m, mont, ctx);
        for (uint64_t g = 0; g < G; g++) {
            int mask = 0;
            for (int b = 0; b < WIN_BITS; b++) {
                uint64_t k = g * WIN_BITS + (uint64_t)b;
                if (k < M) {
                    BN_lshift1(rem[k], rem[k]);
                    if (BN_cmp(rem[k], l) >= 0) {
                        BN_sub(rem[k], rem[k], l);
                        mask |= (1 << b);
                    }
                }
            }
            if (mask) {
                BN_mod_mul_montgomery(pi_m, pi_m, W[g][mask], mont, ctx);
            }
        }
    }

    BN_from_montgomery(pi_out, pi_m, mont, ctx);

    for (uint64_t k = 0; k < M; k++) BN_free(rem[k]);
    free(rem);
    for (uint64_t g = 0; g < G; g++) {
        for (int mask = 0; mask < WIN_SIZE; mask++) BN_free(W[g][mask]);
    }
    free(W);
    BN_free(pi_m);
    BN_free(one_m);
    BN_free(two);
    BN_free(exp);
    BN_free(l);
}

static void cmd_step(double seconds) {
    char sN[MOD_HEX + 1], sx_prev[MOD_HEX + 1], sT[64];
    if (!read_json_field("genesis.json", "N", sN, sizeof(sN)) ||
        !read_json_field("state.json", "y", sx_prev, sizeof(sx_prev)) ||
        !read_json_field("state.json", "T_total", sT, sizeof(sT))) {
        fprintf(stderr, "Missing genesis.json or state.json\n");
        exit(1);
    }

    BN_CTX *ctx = BN_CTX_new();
    BIGNUM *N = NULL, *y = NULL, *pi = BN_new();
    BN_hex2bn(&N, sN);
    BN_hex2bn(&y, sx_prev);

    BN_MONT_CTX *mont = BN_MONT_CTX_new();
    BN_MONT_CTX_set(mont, N, ctx);
    BN_to_montgomery(y, y, mont, ctx);

    uint64_t T_prev = strtoull(sT, NULL, 10);
    size_t cap = 16384;
    BIGNUM **C = malloc(sizeof(BIGNUM *) * cap);
    uint64_t M = 0;

    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    while (1) {
        if (M == cap) {
            cap *= 2;
            C = realloc(C, sizeof(BIGNUM *) * cap);
        }
        C[M++] = BN_dup(y);
        for (uint64_t i = 0; i < BLOCK_SIZE; i++) {
            BN_mod_mul_montgomery(y, y, y, mont, ctx);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        if (elapsed >= seconds) break;
    }

    uint64_t T_window = M * BLOCK_SIZE;
    uint64_t T_total = T_prev + T_window;

    BIGNUM *y_std = BN_new();
    BN_from_montgomery(y_std, y, mont, ctx);
    char sy_new[MOD_HEX + 1], spi[MOD_HEX + 1];
    bn_to_hex512(sy_new, y_std);

    generate_proof(pi, N, mont, sN, sx_prev, sy_new, C, M, ctx);
    bn_to_hex512(spi, pi);

    FILE *fs = fopen("state.json", "w");
    fprintf(fs, "{\n  \"T_total\": %llu,\n  \"T_window\": %llu,\n  \"x_start\": \"%s\",\n  \"y\": \"%s\",\n  \"pi\": \"%s\"\n}\n",
            (unsigned long long)T_total, (unsigned long long)T_window, sx_prev, sy_new, spi);
    fclose(fs);

    uint8_t y_bin[MOD_BYTES], pi_bin[MOD_BYTES];
    BN_bn2binpad(y_std, y_bin, MOD_BYTES);
    BN_bn2binpad(pi, pi_bin, MOD_BYTES);
    FILE *fe = fopen("epoch.bin", "ab");
    fwrite(&T_total, sizeof(uint64_t), 1, fe);
    fwrite(y_bin, 1, MOD_BYTES, fe);
    fwrite(pi_bin, 1, MOD_BYTES, fe);
    fclose(fe);

    for (uint64_t k = 0; k < M; k++) BN_free(C[k]);
    free(C);
    BN_free(y_std);
    BN_free(pi);
    BN_free(y);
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
