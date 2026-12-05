#if defined(__x86_64__)
.text

/*
 * Hand-tuned AVX-512 IFMA 2048-bit (40 x 52-bit limbs) Montgomery squaring kernels.
 * SysV AMD64 ABI:
 *   %rdi = uint64_t a[48]       (64-byte aligned)
 *   %rsi = const uint64_t N[48] (64-byte aligned)
 *   %rdx = uint64_t inv52
 *   %rcx = uint64_t steps
 *
 * Register map:
 *   zmm0..zmm4   : a0..a4
 *   zmm5..zmm9   : n0..n4
 *   zmm10..zmm14 : t0..t4
 *   zmm15        : vm / scratch
 *   zmm16        : vc / scratch
 *   zmm17        : s0 / scratch
 *   zmm18..zmm19 : vai0, vai1 / carry scratch
 *   zmm20        : vinv
 *   zmm21        : vmask52 (0x000fffffffffffff)
 *   zmm22        : vnot52  (~0x000fffffffffffff)
 *   zmm23        : zero
 *   zmm24..zmm31 : idx0..idx7 (in ifma_asm_reg_u40) or carry temps
 *   k1           : 0x01 (lane-0 mask)
 */

.macro CARRY_NORM_ASM label_loop
    vpsrlq $52, %zmm10, %zmm15
    vpsrlq $52, %zmm11, %zmm16
    vpsrlq $52, %zmm12, %zmm17
    vpsrlq $52, %zmm13, %zmm18
    vpsrlq $52, %zmm14, %zmm19
    vpandq %zmm21, %zmm10, %zmm10
    vpandq %zmm21, %zmm11, %zmm11
    vpandq %zmm21, %zmm12, %zmm12
    vpandq %zmm21, %zmm13, %zmm13
    vpandq %zmm21, %zmm14, %zmm14
    valignq $7, %zmm18, %zmm19, %zmm24
    valignq $7, %zmm17, %zmm18, %zmm25
    valignq $7, %zmm16, %zmm17, %zmm26
    valignq $7, %zmm15, %zmm16, %zmm27
    valignq $7, %zmm23, %zmm15, %zmm28
    vpaddq %zmm24, %zmm14, %zmm14
    vpaddq %zmm25, %zmm13, %zmm13
    vpaddq %zmm26, %zmm12, %zmm12
    vpaddq %zmm27, %zmm11, %zmm11
    vpaddq %zmm28, %zmm10, %zmm10
    vmovdqa64 %zmm10, %zmm15
    vpternlogq $0xFE, %zmm12, %zmm11, %zmm15
    vpternlogq $0xFE, %zmm14, %zmm13, %zmm15
    vptestmq %zmm22, %zmm15, %k2
    kortestb %k2, %k2
    jnz \label_loop
.endm

.macro CARRY_NORM_SLOW label_loop
\label_loop:
    vpsrlq $52, %zmm10, %zmm15
    vpsrlq $52, %zmm11, %zmm16
    vpsrlq $52, %zmm12, %zmm17
    vpsrlq $52, %zmm13, %zmm18
    vpsrlq $52, %zmm14, %zmm19
    vpandq %zmm21, %zmm10, %zmm10
    vpandq %zmm21, %zmm11, %zmm11
    vpandq %zmm21, %zmm12, %zmm12
    vpandq %zmm21, %zmm13, %zmm13
    vpandq %zmm21, %zmm14, %zmm14
    valignq $7, %zmm18, %zmm19, %zmm24
    valignq $7, %zmm17, %zmm18, %zmm25
    valignq $7, %zmm16, %zmm17, %zmm26
    valignq $7, %zmm15, %zmm16, %zmm27
    valignq $7, %zmm23, %zmm15, %zmm28
    vpaddq %zmm24, %zmm14, %zmm14
    vpaddq %zmm25, %zmm13, %zmm13
    vpaddq %zmm26, %zmm12, %zmm12
    vpaddq %zmm27, %zmm11, %zmm11
    vpaddq %zmm28, %zmm10, %zmm10
    vmovdqa64 %zmm10, %zmm15
    vpternlogq $0xFE, %zmm12, %zmm11, %zmm15
    vpternlogq $0xFE, %zmm14, %zmm13, %zmm15
    vptestmq %zmm22, %zmm15, %k2
    kortestb %k2, %k2
    jnz \label_loop
.endm

/* Single EVEX {1to8} CIOS step with early t0 critical-path forwarding */
.macro EVEX_STEP disp
    vpmadd52luq \disp(%rsp){1to8}, %zmm0, %zmm10
    vpxord %zmm15, %zmm15, %zmm15
    vpmadd52luq %zmm20, %zmm10, %zmm15
    vpmadd52luq \disp(%rsp){1to8}, %zmm1, %zmm11
    vpmadd52luq \disp(%rsp){1to8}, %zmm2, %zmm12
    vpmadd52luq \disp(%rsp){1to8}, %zmm3, %zmm13
    vpmadd52luq \disp(%rsp){1to8}, %zmm4, %zmm14
    vpbroadcastq %xmm15, %zmm15
    vpmadd52luq %zmm5, %zmm15, %zmm10
    vpsrlq $52, %zmm10, %zmm16{%k1}{z}
    vpmadd52luq %zmm6, %zmm15, %zmm11
    vpmadd52luq %zmm7, %zmm15, %zmm12
    vpmadd52luq %zmm8, %zmm15, %zmm13
    vpmadd52luq %zmm9, %zmm15, %zmm14
    valignq $1, %zmm10, %zmm11, %zmm17
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14
    vpmadd52huq \disp(%rsp){1to8}, %zmm0, %zmm17
    vpmadd52huq %zmm5, %zmm15, %zmm17
    vpaddq %zmm16, %zmm17, %zmm10
    vpmadd52huq \disp(%rsp){1to8}, %zmm1, %zmm11
    vpmadd52huq \disp(%rsp){1to8}, %zmm2, %zmm12
    vpmadd52huq \disp(%rsp){1to8}, %zmm3, %zmm13
    vpmadd52huq \disp(%rsp){1to8}, %zmm4, %zmm14
    vpmadd52huq %zmm6, %zmm15, %zmm11
    vpmadd52huq %zmm7, %zmm15, %zmm12
    vpmadd52huq %zmm8, %zmm15, %zmm13
    vpmadd52huq %zmm9, %zmm15, %zmm14
.endm

.macro EVEX_BLK8 base
    EVEX_STEP (\base + 0)
    EVEX_STEP (\base + 8)
    EVEX_STEP (\base + 16)
    EVEX_STEP (\base + 24)
    EVEX_STEP (\base + 32)
    EVEX_STEP (\base + 40)
    EVEX_STEP (\base + 48)
    EVEX_STEP (\base + 56)
.endm

.globl ifma_asm_evex_u40
.type ifma_asm_evex_u40, @function
.p2align 6
ifma_asm_evex_u40:
    testq %rcx, %rcx
    jz .Levex_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $320, %rsp

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %zmm23, %zmm23, %zmm23
    movl $1, %eax
    kmovw %eax, %k1

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Levex_loop:
    vpxord %zmm10, %zmm10, %zmm10
    vpxord %zmm11, %zmm11, %zmm11
    vpxord %zmm12, %zmm12, %zmm12
    vpxord %zmm13, %zmm13, %zmm13
    vpxord %zmm14, %zmm14, %zmm14

    EVEX_BLK8 0
    EVEX_BLK8 64
    EVEX_BLK8 128
    EVEX_BLK8 192
    EVEX_BLK8 256

    /* Fast-path carry normalization */
    vpsrlq $52, %zmm10, %zmm15
    vpsrlq $52, %zmm11, %zmm16
    vpsrlq $52, %zmm12, %zmm17
    vpsrlq $52, %zmm13, %zmm18
    vpsrlq $52, %zmm14, %zmm19
    vpandq %zmm21, %zmm10, %zmm10
    vpandq %zmm21, %zmm11, %zmm11
    vpandq %zmm21, %zmm12, %zmm12
    vpandq %zmm21, %zmm13, %zmm13
    vpandq %zmm21, %zmm14, %zmm14
    valignq $7, %zmm18, %zmm19, %zmm24
    valignq $7, %zmm17, %zmm18, %zmm25
    valignq $7, %zmm16, %zmm17, %zmm26
    valignq $7, %zmm15, %zmm16, %zmm27
    valignq $7, %zmm23, %zmm15, %zmm28
    vpaddq %zmm24, %zmm14, %zmm14
    vpaddq %zmm25, %zmm13, %zmm13
    vpaddq %zmm26, %zmm12, %zmm12
    vpaddq %zmm27, %zmm11, %zmm11
    vpaddq %zmm28, %zmm10, %zmm10
    vmovdqa64 %zmm10, %zmm15
    vpternlogq $0xFE, %zmm12, %zmm11, %zmm15
    vpternlogq $0xFE, %zmm14, %zmm13, %zmm15
    vptestmq %zmm22, %zmm15, %k2
    kortestb %k2, %k2
    jnz .Levex_carry_slow
.Levex_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Levex_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Levex_ret:
    ret

.Levex_carry_slow:
    CARRY_NORM_SLOW .Levex_carry_loop
    jmp .Levex_carry_done


/*
 * Zero-load register-pinned 40-step unrolled kernel (no stack traffic in loop).
 * Uses zmm24..zmm31 for idx0..idx7.
 */
.macro REG_STEP areg, idxreg
    vpermq \areg, \idxreg, %zmm18
    vpmadd52luq %zmm0, %zmm18, %zmm10
    vpxord %zmm15, %zmm15, %zmm15
    vpmadd52luq %zmm20, %zmm10, %zmm15
    vpmadd52luq %zmm1, %zmm18, %zmm11
    vpmadd52luq %zmm2, %zmm18, %zmm12
    vpmadd52luq %zmm3, %zmm18, %zmm13
    vpmadd52luq %zmm4, %zmm18, %zmm14
    vpbroadcastq %xmm15, %zmm15
    vpmadd52luq %zmm5, %zmm15, %zmm10
    vpsrlq $52, %zmm10, %zmm16{%k1}{z}
    vpmadd52luq %zmm6, %zmm15, %zmm11
    vpmadd52luq %zmm7, %zmm15, %zmm12
    vpmadd52luq %zmm8, %zmm15, %zmm13
    vpmadd52luq %zmm9, %zmm15, %zmm14
    valignq $1, %zmm10, %zmm11, %zmm17
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14
    vpmadd52huq %zmm0, %zmm18, %zmm17
    vpmadd52huq %zmm5, %zmm15, %zmm17
    vpaddq %zmm16, %zmm17, %zmm10
    vpmadd52huq %zmm1, %zmm18, %zmm11
    vpmadd52huq %zmm2, %zmm18, %zmm12
    vpmadd52huq %zmm3, %zmm18, %zmm13
    vpmadd52huq %zmm4, %zmm18, %zmm14
    vpmadd52huq %zmm6, %zmm15, %zmm11
    vpmadd52huq %zmm7, %zmm15, %zmm12
    vpmadd52huq %zmm8, %zmm15, %zmm13
    vpmadd52huq %zmm9, %zmm15, %zmm14
.endm

.macro REG_BLK8 areg
    REG_STEP \areg, %zmm24
    REG_STEP \areg, %zmm25
    REG_STEP \areg, %zmm26
    REG_STEP \areg, %zmm27
    REG_STEP \areg, %zmm28
    REG_STEP \areg, %zmm29
    REG_STEP \areg, %zmm30
    REG_STEP \areg, %zmm31
.endm

.globl ifma_asm_reg_u40
.type ifma_asm_reg_u40, @function
.p2align 6
ifma_asm_reg_u40:
    testq %rcx, %rcx
    jz .Lreg_ret

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %zmm23, %zmm23, %zmm23
    movl $1, %eax
    kmovw %eax, %k1

    /* Broadcast permutation indices 0..7 into zmm24..zmm31 */
    vpxord %zmm24, %zmm24, %zmm24
    movl $1, %eax; vpbroadcastq %rax, %zmm25
    movl $2, %eax; vpbroadcastq %rax, %zmm26
    movl $3, %eax; vpbroadcastq %rax, %zmm27
    movl $4, %eax; vpbroadcastq %rax, %zmm28
    movl $5, %eax; vpbroadcastq %rax, %zmm29
    movl $6, %eax; vpbroadcastq %rax, %zmm30
    movl $7, %eax; vpbroadcastq %rax, %zmm31

.p2align 6
.Lreg_loop:
    vpxord %zmm10, %zmm10, %zmm10
    vpxord %zmm11, %zmm11, %zmm11
    vpxord %zmm12, %zmm12, %zmm12
    vpxord %zmm13, %zmm13, %zmm13
    vpxord %zmm14, %zmm14, %zmm14

    REG_BLK8 %zmm0
    REG_BLK8 %zmm1
    REG_BLK8 %zmm2
    REG_BLK8 %zmm3
    REG_BLK8 %zmm4

    /* Carry normalization (using zmm15..zmm19, leaving zmm24..zmm31 untouched!) */
    vpsrlq $52, %zmm10, %zmm15
    vpsrlq $52, %zmm11, %zmm16
    vpsrlq $52, %zmm12, %zmm17
    vpsrlq $52, %zmm13, %zmm18
    vpsrlq $52, %zmm14, %zmm19
    vpandq %zmm21, %zmm10, %zmm10
    vpandq %zmm21, %zmm11, %zmm11
    vpandq %zmm21, %zmm12, %zmm12
    vpandq %zmm21, %zmm13, %zmm13
    vpandq %zmm21, %zmm14, %zmm14
    valignq $7, %zmm18, %zmm19, %zmm0
    vpaddq %zmm0, %zmm14, %zmm14
    valignq $7, %zmm17, %zmm18, %zmm0
    vpaddq %zmm0, %zmm13, %zmm13
    valignq $7, %zmm16, %zmm17, %zmm0
    vpaddq %zmm0, %zmm12, %zmm12
    valignq $7, %zmm15, %zmm16, %zmm0
    vpaddq %zmm0, %zmm11, %zmm11
    valignq $7, %zmm23, %zmm15, %zmm0
    vpaddq %zmm0, %zmm10, %zmm10
    vmovdqa64 %zmm10, %zmm15
    vpternlogq $0xFE, %zmm12, %zmm11, %zmm15
    vpternlogq $0xFE, %zmm14, %zmm13, %zmm15
    vptestmq %zmm22, %zmm15, %k2
    kortestb %k2, %k2
    jnz .Lreg_carry_slow
.Lreg_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    decq %rcx
    jnz .Lreg_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)
    vzeroupper
.Lreg_ret:
    ret

.Lreg_carry_slow:
.Lreg_carry_loop:
    vpsrlq $52, %zmm10, %zmm15
    vpsrlq $52, %zmm11, %zmm16
    vpsrlq $52, %zmm12, %zmm17
    vpsrlq $52, %zmm13, %zmm18
    vpsrlq $52, %zmm14, %zmm19
    vpandq %zmm21, %zmm10, %zmm10
    vpandq %zmm21, %zmm11, %zmm11
    vpandq %zmm21, %zmm12, %zmm12
    vpandq %zmm21, %zmm13, %zmm13
    vpandq %zmm21, %zmm14, %zmm14
    valignq $7, %zmm18, %zmm19, %zmm0
    vpaddq %zmm0, %zmm14, %zmm14
    valignq $7, %zmm17, %zmm18, %zmm0
    vpaddq %zmm0, %zmm13, %zmm13
    valignq $7, %zmm16, %zmm17, %zmm0
    vpaddq %zmm0, %zmm12, %zmm12
    valignq $7, %zmm15, %zmm16, %zmm0
    vpaddq %zmm0, %zmm11, %zmm11
    valignq $7, %zmm23, %zmm15, %zmm0
    vpaddq %zmm0, %zmm10, %zmm10
    vmovdqa64 %zmm10, %zmm15
    vpternlogq $0xFE, %zmm12, %zmm11, %zmm15
    vpternlogq $0xFE, %zmm14, %zmm13, %zmm15
    vptestmq %zmm22, %zmm15, %k2
    kortestb %k2, %k2
    jnz .Lreg_carry_loop
    jmp .Lreg_carry_done


/* =========================================================================
 * Optimized EVEX {1to8} with 128-bit XMM vc shift (no k1 mask penalty)
 * ========================================================================= */
.macro EVEX_XMMVC_STEP disp
    vpmadd52luq \disp(%rsp){1to8}, %zmm0, %zmm10
    vpmadd52luq \disp(%rsp){1to8}, %zmm1, %zmm11
    vpmadd52luq \disp(%rsp){1to8}, %zmm2, %zmm12
    vpmadd52luq \disp(%rsp){1to8}, %zmm3, %zmm13
    vpmadd52luq \disp(%rsp){1to8}, %zmm4, %zmm14
    vpxord %xmm15, %xmm15, %xmm15
    vpmadd52luq %zmm20, %zmm10, %zmm15
    vpbroadcastq %xmm15, %zmm15
    vpmadd52luq %zmm5, %zmm15, %zmm10
    vpmadd52luq %zmm6, %zmm15, %zmm11
    vpmadd52luq %zmm7, %zmm15, %zmm12
    vpmadd52luq %zmm8, %zmm15, %zmm13
    vpmadd52luq %zmm9, %zmm15, %zmm14
    vmovq %xmm10, %xmm16
    valignq $1, %zmm10, %zmm11, %zmm17
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14
    vpmadd52huq \disp(%rsp){1to8}, %zmm0, %zmm17
    vpmadd52huq \disp(%rsp){1to8}, %zmm1, %zmm11
    vpmadd52huq \disp(%rsp){1to8}, %zmm2, %zmm12
    vpmadd52huq \disp(%rsp){1to8}, %zmm3, %zmm13
    vpmadd52huq \disp(%rsp){1to8}, %zmm4, %zmm14
    vpmadd52huq %zmm5, %zmm15, %zmm17
    vpmadd52huq %zmm6, %zmm15, %zmm11
    vpmadd52huq %zmm7, %zmm15, %zmm12
    vpmadd52huq %zmm8, %zmm15, %zmm13
    vpmadd52huq %zmm9, %zmm15, %zmm14
    vpsrlq $52, %xmm16, %xmm16
    vpaddq %zmm16, %zmm17, %zmm10
.endm

.macro EVEX_XMMVC_BLK8 base
    EVEX_XMMVC_STEP (\base + 0)
    EVEX_XMMVC_STEP (\base + 8)
    EVEX_XMMVC_STEP (\base + 16)
    EVEX_XMMVC_STEP (\base + 24)
    EVEX_XMMVC_STEP (\base + 32)
    EVEX_XMMVC_STEP (\base + 40)
    EVEX_XMMVC_STEP (\base + 48)
    EVEX_XMMVC_STEP (\base + 56)
.endm

.globl ifma_asm_u40_xmmvc
.type ifma_asm_u40_xmmvc, @function
.p2align 6
ifma_asm_u40_xmmvc:
    testq %rcx, %rcx
    jz .Lxmmvc_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $320, %rsp

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %xmm23, %xmm23, %xmm23

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Lxmmvc_loop:
    vpxord %xmm10, %xmm10, %xmm10
    vpxord %xmm11, %xmm11, %xmm11
    vpxord %xmm12, %xmm12, %xmm12
    vpxord %xmm13, %xmm13, %xmm13
    vpxord %xmm14, %xmm14, %xmm14

    EVEX_XMMVC_BLK8 0
    EVEX_XMMVC_BLK8 64
    EVEX_XMMVC_BLK8 128
    EVEX_XMMVC_BLK8 192
    EVEX_XMMVC_BLK8 256

    CARRY_NORM_ASM .Lxmmvc_carry_slow
.Lxmmvc_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Lxmmvc_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Lxmmvc_ret:
    ret

.Lxmmvc_carry_slow:
    CARRY_NORM_SLOW .Lxmmvc_carry_loop
    jmp .Lxmmvc_carry_done


/* =========================================================================
 * Parallel-Hi CIOS (19-cycle critical path vs 27-cycle serialized CIOS)
 * Computes hi52(a[i]*a) and hi52(vm*n) into h0..h4 (zmm15..19) concurrently
 * while vm broadcast & valignq execute, cutting 8 cycles off t0[0] chain.
 * ========================================================================= */
.macro PARHI_STEP disp
    vpxord %xmm15, %xmm15, %xmm15
    vpxord %xmm16, %xmm16, %xmm16
    vpxord %xmm17, %xmm17, %xmm17
    vpxord %xmm18, %xmm18, %xmm18
    vpxord %xmm19, %xmm19, %xmm19
    vpxord %xmm24, %xmm24, %xmm24

    vpmadd52luq \disp(%rsp){1to8}, %zmm0, %zmm10
    vpmadd52huq \disp(%rsp){1to8}, %zmm0, %zmm15
    vpmadd52luq %zmm20, %zmm10, %zmm24
    vpmadd52luq \disp(%rsp){1to8}, %zmm1, %zmm11
    vpmadd52huq \disp(%rsp){1to8}, %zmm1, %zmm16
    vpmadd52luq \disp(%rsp){1to8}, %zmm2, %zmm12
    vpmadd52huq \disp(%rsp){1to8}, %zmm2, %zmm17
    vpmadd52luq \disp(%rsp){1to8}, %zmm3, %zmm13
    vpmadd52huq \disp(%rsp){1to8}, %zmm3, %zmm18
    vpmadd52luq \disp(%rsp){1to8}, %zmm4, %zmm14
    vpmadd52huq \disp(%rsp){1to8}, %zmm4, %zmm19

    vpbroadcastq %xmm24, %zmm24

    vpmadd52luq %zmm5, %zmm24, %zmm10
    vpmadd52huq %zmm5, %zmm24, %zmm15
    vmovq %xmm10, %xmm25
    vpmadd52luq %zmm6, %zmm24, %zmm11
    vpmadd52huq %zmm6, %zmm24, %zmm16
    vpmadd52luq %zmm7, %zmm24, %zmm12
    vpmadd52huq %zmm7, %zmm24, %zmm17
    vpmadd52luq %zmm8, %zmm24, %zmm13
    vpmadd52huq %zmm8, %zmm24, %zmm18
    vpmadd52luq %zmm9, %zmm24, %zmm14
    vpmadd52huq %zmm9, %zmm24, %zmm19

    vpsrlq $52, %xmm25, %xmm25
    valignq $1, %zmm10, %zmm11, %zmm26
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14

    vpaddq %zmm25, %zmm15, %zmm15
    vpaddq %zmm15, %zmm26, %zmm10
    vpaddq %zmm16, %zmm11, %zmm11
    vpaddq %zmm17, %zmm12, %zmm12
    vpaddq %zmm18, %zmm13, %zmm13
    vpaddq %zmm19, %zmm14, %zmm14
.endm

.macro PARHI_BLK8 base
    PARHI_STEP (\base + 0)
    PARHI_STEP (\base + 8)
    PARHI_STEP (\base + 16)
    PARHI_STEP (\base + 24)
    PARHI_STEP (\base + 32)
    PARHI_STEP (\base + 40)
    PARHI_STEP (\base + 48)
    PARHI_STEP (\base + 56)
.endm

.globl ifma_asm_parhi_u40
.type ifma_asm_parhi_u40, @function
.p2align 6
ifma_asm_parhi_u40:
    testq %rcx, %rcx
    jz .Lparhi_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $320, %rsp

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %xmm23, %xmm23, %xmm23

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Lparhi_loop:
    vpxord %xmm10, %xmm10, %xmm10
    vpxord %xmm11, %xmm11, %xmm11
    vpxord %xmm12, %xmm12, %xmm12
    vpxord %xmm13, %xmm13, %xmm13
    vpxord %xmm14, %xmm14, %xmm14

    PARHI_BLK8 0
    PARHI_BLK8 64
    PARHI_BLK8 128
    PARHI_BLK8 192
    PARHI_BLK8 256

    CARRY_NORM_ASM .Lparhi_carry_slow
.Lparhi_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Lparhi_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Lparhi_ret:
    ret

.Lparhi_carry_slow:
    CARRY_NORM_SLOW .Lparhi_carry_loop
    jmp .Lparhi_carry_done


/* =========================================================================
 * Phase 1 Macro: Block-Symmetric Squaring P0..P9 = A * A (240 IFMAs vs 400)
 * Inputs: a0..a4 in zmm0..4 AND [rsp+0..319], n0..n4 preserved in zmm5..9
 * Outputs: P0..P9 in zmm10..19
 * ========================================================================= */
.macro SQR_STEP_4 disp, lreg, w1, w2, w3, w4
    vpmadd52luq \disp(%rsp){1to8}, %zmm1, \w1
    vpmadd52luq \disp(%rsp){1to8}, %zmm2, \w2
    vpmadd52luq \disp(%rsp){1to8}, %zmm3, \w3
    vpmadd52luq \disp(%rsp){1to8}, %zmm4, \w4
    valignq $1, \lreg, \w1, \lreg
    valignq $1, \w1, \w2, \w1
    valignq $1, \w2, \w3, \w2
    valignq $1, \w3, \w4, \w3
    valignq $1, \w4, %zmm23, \w4
    vpmadd52huq \disp(%rsp){1to8}, %zmm1, \w1
    vpmadd52huq \disp(%rsp){1to8}, %zmm2, \w2
    vpmadd52huq \disp(%rsp){1to8}, %zmm3, \w3
    vpmadd52huq \disp(%rsp){1to8}, %zmm4, \w4
.endm

.macro SQR_STEP_3 disp, lreg, w1, w2, w3
    vpmadd52luq \disp(%rsp){1to8}, %zmm2, \w1
    vpmadd52luq \disp(%rsp){1to8}, %zmm3, \w2
    vpmadd52luq \disp(%rsp){1to8}, %zmm4, \w3
    valignq $1, \lreg, \w1, \lreg
    valignq $1, \w1, \w2, \w1
    valignq $1, \w2, \w3, \w2
    valignq $1, \w3, %zmm23, \w3
    vpmadd52huq \disp(%rsp){1to8}, %zmm2, \w1
    vpmadd52huq \disp(%rsp){1to8}, %zmm3, \w2
    vpmadd52huq \disp(%rsp){1to8}, %zmm4, \w3
.endm

.macro SQR_STEP_2 disp, lreg, w1, w2
    vpmadd52luq \disp(%rsp){1to8}, %zmm3, \w1
    vpmadd52luq \disp(%rsp){1to8}, %zmm4, \w2
    valignq $1, \lreg, \w1, \lreg
    valignq $1, \w1, \w2, \w1
    valignq $1, \w2, %zmm23, \w2
    vpmadd52huq \disp(%rsp){1to8}, %zmm3, \w1
    vpmadd52huq \disp(%rsp){1to8}, %zmm4, \w2
.endm

.macro SQR_STEP_1 disp, vec, lreg, w1
    vpmadd52luq \disp(%rsp){1to8}, \vec, \w1
    valignq $1, \lreg, \w1, \lreg
    valignq $1, \w1, %zmm23, \w1
    vpmadd52huq \disp(%rsp){1to8}, \vec, \w1
.endm

.macro SQUARE_5X5_TO_P
    /* u = 0: A0 * [A1..A4] -> zmm11..15 (P1..P5) */
    vpxord %xmm11, %xmm11, %xmm11
    vpxord %xmm12, %xmm12, %xmm12
    vpxord %xmm13, %xmm13, %xmm13
    vpxord %xmm14, %xmm14, %xmm14
    vpxord %xmm15, %xmm15, %xmm15
    SQR_STEP_4 0,  %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 8,  %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 16, %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 24, %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 32, %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 40, %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 48, %zmm11, %zmm12, %zmm13, %zmm14, %zmm15
    SQR_STEP_4 56, %zmm11, %zmm12, %zmm13, %zmm14, %zmm15

    /* u = 1: A1 * [A2..A4] -> zmm24..27 (L3, W1..W3 -> P3..P6) */
    vpxord %xmm24, %xmm24, %xmm24
    vpxord %xmm25, %xmm25, %xmm25
    vpxord %xmm26, %xmm26, %xmm26
    vpxord %xmm27, %xmm27, %xmm27
    SQR_STEP_3 64,  %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 72,  %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 80,  %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 88,  %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 96,  %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 104, %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 112, %zmm24, %zmm25, %zmm26, %zmm27
    SQR_STEP_3 120, %zmm24, %zmm25, %zmm26, %zmm27

    /* u = 2: A2 * [A3..A4] -> zmm28..30 (L5, W1..W2 -> P5..P7) */
    vpxord %xmm28, %xmm28, %xmm28
    vpxord %xmm29, %xmm29, %xmm29
    vpxord %xmm30, %xmm30, %xmm30
    SQR_STEP_2 128, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 136, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 144, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 152, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 160, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 168, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 176, %zmm28, %zmm29, %zmm30
    SQR_STEP_2 184, %zmm28, %zmm29, %zmm30

    /* u = 3: A3 * A4 -> zmm31, zmm18 (L7, W1 -> P7..P8) */
    vpxord %xmm31, %xmm31, %xmm31
    vpxord %xmm18, %xmm18, %xmm18
    SQR_STEP_1 192, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 200, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 208, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 216, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 224, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 232, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 240, %zmm4, %zmm31, %zmm18
    SQR_STEP_1 248, %zmm4, %zmm31, %zmm18

    /* Merge off-diagonal into P1..P8 (zmm11..18) and double */
    vpaddq %zmm24, %zmm13, %zmm13
    vpaddq %zmm25, %zmm14, %zmm14
    vpaddq %zmm26, %zmm15, %zmm15
    vpaddq %zmm28, %zmm15, %zmm15
    vpaddq %zmm27, %zmm29, %zmm16
    vpaddq %zmm30, %zmm31, %zmm17

    vpaddq %zmm11, %zmm11, %zmm11
    vpaddq %zmm12, %zmm12, %zmm12
    vpaddq %zmm13, %zmm13, %zmm13
    vpaddq %zmm14, %zmm14, %zmm14
    vpaddq %zmm15, %zmm15, %zmm15
    vpaddq %zmm16, %zmm16, %zmm16
    vpaddq %zmm17, %zmm17, %zmm17
    vpaddq %zmm18, %zmm18, %zmm18

    /* Diagonal blocks: u = 0..4 in parallel across disjoint accumulators */
    vpxord %xmm10, %xmm10, %xmm10
    vpxord %xmm24, %xmm24, %xmm24
    vpxord %xmm25, %xmm25, %xmm25
    vpxord %xmm26, %xmm26, %xmm26
    vpxord %xmm27, %xmm27, %xmm27
    vpxord %xmm28, %xmm28, %xmm28
    vpxord %xmm29, %xmm29, %xmm29
    vpxord %xmm30, %xmm30, %xmm30
    vpxord %xmm31, %xmm31, %xmm31
    vpxord %xmm19, %xmm19, %xmm19

    .irp k, 0, 8, 16, 24, 32, 40, 48, 56
        SQR_STEP_1 (\k + 0),   %zmm0, %zmm10, %zmm24
        SQR_STEP_1 (\k + 64),  %zmm1, %zmm25, %zmm26
        SQR_STEP_1 (\k + 128), %zmm2, %zmm27, %zmm28
        SQR_STEP_1 (\k + 192), %zmm3, %zmm29, %zmm30
        SQR_STEP_1 (\k + 256), %zmm4, %zmm31, %zmm19
    .endr

    vpaddq %zmm24, %zmm11, %zmm11
    vpaddq %zmm25, %zmm12, %zmm12
    vpaddq %zmm26, %zmm13, %zmm13
    vpaddq %zmm27, %zmm14, %zmm14
    vpaddq %zmm28, %zmm15, %zmm15
    vpaddq %zmm29, %zmm16, %zmm16
    vpaddq %zmm30, %zmm17, %zmm17
    vpaddq %zmm31, %zmm18, %zmm18
.endm


/* =========================================================================
 * Kernel C: Symmetric A*A + Register-Resident Parallel-Hi 1-Limb REDC
 * Zero stack loads/stores in REDC loop; 680 IFMAs total; 15 cyc/step REDC.
 * Phase 2 map:
 *   zmm0..3 : P6..P9        zmm5..9   : n0..n4
 *   zmm10..15: t0..t5       zmm16..19,4 : h0..h4
 *   zmm20..23: vinv, vmask52, vnot52, zero
 *   zmm24..26: vm, vc, s0
 * ========================================================================= */
.macro REDC1_STEP
    vpxord %xmm16, %xmm16, %xmm16
    vpxord %xmm17, %xmm17, %xmm17
    vpxord %xmm18, %xmm18, %xmm18
    vpxord %xmm19, %xmm19, %xmm19
    vpxord %xmm4,  %xmm4,  %xmm4
    vpxord %xmm24, %xmm24, %xmm24

    vpmadd52luq %zmm20, %zmm10, %zmm24
    vpbroadcastq %xmm24, %zmm24

    vpmadd52luq %zmm5, %zmm24, %zmm10
    vpmadd52huq %zmm5, %zmm24, %zmm16
    vmovq %xmm10, %xmm25
    vpmadd52luq %zmm6, %zmm24, %zmm11
    vpmadd52huq %zmm6, %zmm24, %zmm17
    vpmadd52luq %zmm7, %zmm24, %zmm12
    vpmadd52huq %zmm7, %zmm24, %zmm18
    vpmadd52luq %zmm8, %zmm24, %zmm13
    vpmadd52huq %zmm8, %zmm24, %zmm19
    vpmadd52luq %zmm9, %zmm24, %zmm14
    vpmadd52huq %zmm9, %zmm24, %zmm4

    vpsrlq $52, %xmm25, %xmm25
    valignq $1, %zmm10, %zmm11, %zmm26
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm15, %zmm14
    valignq $1, %zmm15, %zmm23, %zmm15

    vpaddq %zmm25, %zmm16, %zmm16
    vpaddq %zmm16, %zmm26, %zmm10
    vpaddq %zmm17, %zmm11, %zmm11
    vpaddq %zmm18, %zmm12, %zmm12
    vpaddq %zmm19, %zmm13, %zmm13
    vpaddq %zmm4,  %zmm14, %zmm14
.endm

.macro REDC1_BLK8 next_p
    REDC1_STEP
    REDC1_STEP
    REDC1_STEP
    REDC1_STEP
    REDC1_STEP
    REDC1_STEP
    REDC1_STEP
    REDC1_STEP
    .ifnb \next_p
        vmovdqa64 \next_p, %zmm15
    .endif
.endm

.globl ifma_asm_sos_r1
.type ifma_asm_sos_r1, @function
.p2align 6
ifma_asm_sos_r1:
    testq %rcx, %rcx
    jz .Lsos1_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $320, %rsp

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %xmm23, %xmm23, %xmm23

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Lsos1_loop:
    SQUARE_5X5_TO_P

    vmovdqa64 %zmm16, %zmm0
    vmovdqa64 %zmm17, %zmm1
    vmovdqa64 %zmm18, %zmm2
    vmovdqa64 %zmm19, %zmm3

    REDC1_BLK8 %zmm0
    REDC1_BLK8 %zmm1
    REDC1_BLK8 %zmm2
    REDC1_BLK8 %zmm3
    REDC1_BLK8

    CARRY_NORM_ASM .Lsos1_carry_slow
.Lsos1_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Lsos1_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Lsos1_ret:
    ret

.Lsos1_carry_slow:
    CARRY_NORM_SLOW .Lsos1_carry_loop
    jmp .Lsos1_carry_done


/* =========================================================================
 * Kernel D: Symmetric A*A + Parallel-Hi 2-Limb REDC (Ninv2 mod 2^104)
 * Critical path in Phase 2: ~20 cycles per 2 limbs (10 cyc/limb).
 * Stack map (rsp 64-byte aligned, 1024 bytes):
 *   0..319   : amem[40]
 *   320..575 : P6..P9 spill between Phase 1 & 2
 *   576..959 : nsh0..nsh5 pre-shifted N*2^52 (6 ZMMs)
 *   960..967 : inv1 scalar for broadcast
 * Phase 2 map:
 *   zmm0..4  : nsh0..nsh4      zmm5..9   : n0..n4
 *   zmm10..15: t0..t5          zmm16..20 : h0..h4
 *   zmm21..23: vmask52, vnot52, zero
 *   zmm24: vinv0  zmm25: nsh5  zmm26: q0  zmm27: q1
 *   zmm28..30: temps / h5 / vc1   zmm31: vinv1
 * ========================================================================= */
.macro REDC2_PAIR
    vpxord %xmm16, %xmm16, %xmm16
    vpxord %xmm17, %xmm17, %xmm17
    vpxord %xmm18, %xmm18, %xmm18
    vpxord %xmm19, %xmm19, %xmm19
    vpxord %xmm20, %xmm20, %xmm20

    vmovq %xmm10, %xmm28
    vpsrldq $8, %xmm10, %xmm29
    vpsrlq $52, %xmm28, %xmm28
    vpaddq %xmm28, %xmm29, %xmm29          /* P_1 = t0[1] + (t0[0] >> 52) */

    vpxord %xmm26, %xmm26, %xmm26
    vpxord %xmm27, %xmm27, %xmm27
    vpxord %xmm28, %xmm28, %xmm28
    vpxord %xmm30, %xmm30, %xmm30

    vpmadd52luq %zmm24, %zmm10, %zmm26     /* q0 (lane 0) */
    vpmadd52huq %zmm24, %zmm10, %zmm27     /* hi(p0 * inv0) */
    vpmadd52luq %zmm31, %zmm10, %zmm28     /* lo(p0 * inv1) */
    vpmadd52luq %zmm24, %zmm29, %zmm30     /* lo(P_1 * inv0) */

    vpbroadcastq %xmm26, %zmm26            /* q0 broadcast ready! */
    vpaddq %xmm28, %xmm27, %xmm27
    vpaddq %xmm30, %xmm27, %xmm27
    vpbroadcastq %xmm27, %zmm27            /* q1 broadcast ready! */

    /* Apply q0 * N */
    vpmadd52luq %zmm5, %zmm26, %zmm10
    vpmadd52huq %zmm5, %zmm26, %zmm16
    vmovq %xmm10, %xmm28                   /* t0[0] final */
    vmovq %xmm16, %xmm29                   /* hi(q0 * n0) */
    vpmadd52luq %zmm6, %zmm26, %zmm11
    vpmadd52huq %zmm6, %zmm26, %zmm17
    vpmadd52luq %zmm7, %zmm26, %zmm12
    vpmadd52huq %zmm7, %zmm26, %zmm18
    vpmadd52luq %zmm8, %zmm26, %zmm13
    vpmadd52huq %zmm8, %zmm26, %zmm19
    vpmadd52luq %zmm9, %zmm26, %zmm14
    vpmadd52huq %zmm9, %zmm26, %zmm20

    vpsrlq $52, %xmm28, %xmm28
    vpaddq %xmm29, %xmm28, %xmm28          /* carry_lim0_to_1 */

    /* Apply q1 * N_sh1 (h5 accumulates hi(q1 * n[39]) in zmm30) */
    vpxord %xmm30, %xmm30, %xmm30
    vpmadd52luq %zmm0,  %zmm27, %zmm10
    vpmadd52huq %zmm0,  %zmm27, %zmm16
    vpmadd52luq %zmm1,  %zmm27, %zmm11
    vpmadd52huq %zmm1,  %zmm27, %zmm17
    vpmadd52luq %zmm2,  %zmm27, %zmm12
    vpmadd52huq %zmm2,  %zmm27, %zmm18
    vpmadd52luq %zmm3,  %zmm27, %zmm13
    vpmadd52huq %zmm3,  %zmm27, %zmm19
    vpmadd52luq %zmm4,  %zmm27, %zmm14
    vpmadd52huq %zmm4,  %zmm27, %zmm20
    vpmadd52luq %zmm25, %zmm27, %zmm15
    vpmadd52huq %zmm25, %zmm27, %zmm30

    vpsrldq $8, %xmm10, %xmm29
    vpaddq %xmm28, %xmm29, %xmm29
    vpsrlq $52, %xmm29, %xmm29             /* vc1 */

    valignq $2, %zmm10, %zmm11, %zmm10
    valignq $2, %zmm11, %zmm12, %zmm11
    valignq $2, %zmm12, %zmm13, %zmm12
    valignq $2, %zmm13, %zmm14, %zmm13
    valignq $2, %zmm14, %zmm15, %zmm14
    valignq $2, %zmm15, %zmm23, %zmm15

    valignq $1, %zmm16, %zmm17, %zmm16
    valignq $1, %zmm17, %zmm18, %zmm17
    valignq $1, %zmm18, %zmm19, %zmm18
    valignq $1, %zmm19, %zmm20, %zmm19
    valignq $1, %zmm20, %zmm30, %zmm20

    vpaddq %zmm16, %zmm10, %zmm10
    vpaddq %zmm29, %zmm10, %zmm10
    vpaddq %zmm17, %zmm11, %zmm11
    vpaddq %zmm18, %zmm12, %zmm12
    vpaddq %zmm19, %zmm13, %zmm13
    vpaddq %zmm20, %zmm14, %zmm14
.endm

.macro REDC2_CHUNK p_off
    REDC2_PAIR
    REDC2_PAIR
    REDC2_PAIR
    REDC2_PAIR
    .ifnb \p_off
        vmovdqa64 \p_off(%rsp), %zmm15
    .endif
.endm

.globl ifma_asm_sos_r2
.type ifma_asm_sos_r2, @function
.p2align 6
ifma_asm_sos_r2:
    testq %rcx, %rcx
    jz .Lsos2_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $1024, %rsp

    /* Preserve inv0 in r8; compute inv1 = ((N[1] * inv0 + c0) * inv0) mod 2^52 */
    movq %rdx, %r8
    movabsq $0x000fffffffffffff, %r11
    movq 0(%rsi), %rax
    mulq %r8
    addq $1, %rax
    adcq $0, %rdx
    shrdq $52, %rdx, %rax
    movq 8(%rsi), %r9
    imulq %r8, %r9
    addq %rax, %r9
    andq %r11, %r9
    imulq %r8, %r9
    andq %r11, %r9
    movq %r9, 960(%rsp)
    movq %r8, 968(%rsp)

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vpbroadcastq %r8, %zmm20
    vpbroadcastq %r11, %zmm21
    notq %r11
    vpbroadcastq %r11, %zmm22
    vpxord %xmm23, %xmm23, %xmm23

    /* Precompute N_sh1 = [0, N[0..39]] into [rsp+576..959] (6 ZMMs) */
    valignq $7, %zmm23, %zmm5, %zmm0
    valignq $7, %zmm5,  %zmm6, %zmm1
    valignq $7, %zmm6,  %zmm7, %zmm2
    valignq $7, %zmm7,  %zmm8, %zmm3
    valignq $7, %zmm8,  %zmm9, %zmm4
    valignq $7, %zmm9,  %zmm23, %zmm24
    vmovdqa64 %zmm0,  576(%rsp)
    vmovdqa64 %zmm1,  640(%rsp)
    vmovdqa64 %zmm2,  704(%rsp)
    vmovdqa64 %zmm3,  768(%rsp)
    vmovdqa64 %zmm4,  832(%rsp)
    vmovdqa64 %zmm24, 896(%rsp)

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Lsos2_loop:
    SQUARE_5X5_TO_P

    vmovdqa64 %zmm16, 320(%rsp)
    vmovdqa64 %zmm17, 384(%rsp)
    vmovdqa64 %zmm18, 448(%rsp)
    vmovdqa64 %zmm19, 512(%rsp)

    vmovdqa64 576(%rsp), %zmm0
    vmovdqa64 640(%rsp), %zmm1
    vmovdqa64 704(%rsp), %zmm2
    vmovdqa64 768(%rsp), %zmm3
    vmovdqa64 832(%rsp), %zmm4
    vmovdqa64 896(%rsp), %zmm25
    vpbroadcastq 968(%rsp), %zmm24
    vpbroadcastq 960(%rsp), %zmm31

    REDC2_CHUNK 320
    REDC2_CHUNK 384
    REDC2_CHUNK 448
    REDC2_CHUNK 512
    REDC2_CHUNK

    CARRY_NORM_ASM .Lsos2_carry_slow
.Lsos2_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Lsos2_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Lsos2_ret:
    ret

.Lsos2_carry_slow:
    CARRY_NORM_SLOW .Lsos2_carry_loop
    jmp .Lsos2_carry_done


/* =========================================================================
 * Kernels 5 & 6: 15-cyc & 14-cyc Software-Pipelined Parallel-Hi CIOS
 *   Breaks the 19-cycle critical path of ifma_asm_parhi_u40 by moving
 *   a[i+1]*A (lo into zmm24..28) into the vm latency shadow (cyc 0..4)
 *   and interleaving h_cur (zmm15..19) + p_next + vpaddq before vm*N.
 *   pipe14 additionally computes lane-0 t0_next[0] into xmm30 via 1-cyc
 *   XMM in-lane ops (cyc 11->14), removing the 3-cyc valignq from vm.
 * ========================================================================= */
.macro PIPE15_STEP disp_cur, disp_next
    vpxord %xmm29, %xmm29, %xmm29
    vpmadd52luq %zmm20, %zmm10, %zmm29
    vpbroadcastq %xmm29, %zmm29

    vpxord %xmm15, %xmm15, %xmm15
    vpxord %xmm16, %xmm16, %xmm16
    vpxord %xmm17, %xmm17, %xmm17
    vpxord %xmm18, %xmm18, %xmm18
    vpxord %xmm19, %xmm19, %xmm19
    vpxord %xmm24, %xmm24, %xmm24
    vpxord %xmm25, %xmm25, %xmm25
    vpxord %xmm26, %xmm26, %xmm26
    vpxord %xmm27, %xmm27, %xmm27
    vpxord %xmm28, %xmm28, %xmm28

    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm0, %zmm15
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm0, %zmm24
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm1, %zmm16
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm1, %zmm25
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm2, %zmm17
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm2, %zmm26
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm3, %zmm18
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm3, %zmm27
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm4, %zmm19
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm4, %zmm28

    vpaddq %zmm24, %zmm15, %zmm15
    vpaddq %zmm25, %zmm16, %zmm16
    vpaddq %zmm26, %zmm17, %zmm17
    vpaddq %zmm27, %zmm18, %zmm18
    vpaddq %zmm28, %zmm19, %zmm19

    vpmadd52luq %zmm5, %zmm29, %zmm10
    vpmadd52luq %zmm6, %zmm29, %zmm11
    vpmadd52huq %zmm5, %zmm29, %zmm15
    vpmadd52huq %zmm6, %zmm29, %zmm16
    vpmadd52luq %zmm7, %zmm29, %zmm12
    vpmadd52huq %zmm7, %zmm29, %zmm17
    vpmadd52luq %zmm8, %zmm29, %zmm13
    vpmadd52huq %zmm8, %zmm29, %zmm18
    vpmadd52luq %zmm9, %zmm29, %zmm14
    vpmadd52huq %zmm9, %zmm29, %zmm19

    vmovq %xmm10, %xmm30
    vpsrlq $52, %xmm30, %xmm30
    valignq $1, %zmm10, %zmm11, %zmm10
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14

    vpaddq %zmm30, %zmm15, %zmm15
    vpaddq %zmm15, %zmm10, %zmm10
    vpaddq %zmm16, %zmm11, %zmm11
    vpaddq %zmm17, %zmm12, %zmm12
    vpaddq %zmm18, %zmm13, %zmm13
    vpaddq %zmm19, %zmm14, %zmm14
.endm

.macro PIPE14_STEP disp_cur, disp_next, t0_in
    vpxord %xmm29, %xmm29, %xmm29
    vpmadd52luq %zmm20, \t0_in, %zmm29
    vpbroadcastq %xmm29, %zmm29

    vpxord %xmm15, %xmm15, %xmm15
    vpxord %xmm16, %xmm16, %xmm16
    vpxord %xmm17, %xmm17, %xmm17
    vpxord %xmm18, %xmm18, %xmm18
    vpxord %xmm19, %xmm19, %xmm19
    vpxord %xmm24, %xmm24, %xmm24
    vpxord %xmm25, %xmm25, %xmm25
    vpxord %xmm26, %xmm26, %xmm26
    vpxord %xmm27, %xmm27, %xmm27
    vpxord %xmm28, %xmm28, %xmm28

    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm0, %zmm15
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm0, %zmm24
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm1, %zmm16
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm1, %zmm25
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm2, %zmm17
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm2, %zmm26
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm3, %zmm18
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm3, %zmm27
    vpmadd52huq \disp_cur(%rsp){1to8},  %zmm4, %zmm19
    vpmadd52luq \disp_next(%rsp){1to8}, %zmm4, %zmm28

    vpaddq %zmm24, %zmm15, %zmm15
    vpaddq %zmm25, %zmm16, %zmm16
    vpaddq %zmm26, %zmm17, %zmm17
    vpaddq %zmm27, %zmm18, %zmm18
    vpaddq %zmm28, %zmm19, %zmm19

    vpmadd52luq %zmm5, %zmm29, %zmm10
    vpmadd52huq %zmm5, %zmm29, %zmm15
    vpmadd52luq %zmm6, %zmm29, %zmm11
    vpmadd52huq %zmm6, %zmm29, %zmm16
    vpmadd52luq %zmm7, %zmm29, %zmm12
    vpmadd52huq %zmm7, %zmm29, %zmm17
    vpmadd52luq %zmm8, %zmm29, %zmm13
    vpmadd52huq %zmm8, %zmm29, %zmm18
    vpmadd52luq %zmm9, %zmm29, %zmm14
    vpmadd52huq %zmm9, %zmm29, %zmm19

    vpshufd $0x4e, %xmm10, %xmm30
    vpsrlq $52, %xmm10, %xmm31
    vpaddq %xmm31, %xmm30, %xmm30
    vmovq %xmm31, %xmm31
    vpaddq %xmm15, %xmm30, %xmm30
    vpaddq %zmm31, %zmm15, %zmm15

    valignq $1, %zmm10, %zmm11, %zmm10
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14

    vpaddq %zmm15, %zmm10, %zmm10
    vpaddq %zmm16, %zmm11, %zmm11
    vpaddq %zmm17, %zmm12, %zmm12
    vpaddq %zmm18, %zmm13, %zmm13
    vpaddq %zmm19, %zmm14, %zmm14
.endm

.macro PIPE_FINAL t0_in
    vpxord %xmm29, %xmm29, %xmm29
    vpmadd52luq %zmm20, \t0_in, %zmm29
    vpbroadcastq %xmm29, %zmm29

    vpxord %xmm15, %xmm15, %xmm15
    vpxord %xmm16, %xmm16, %xmm16
    vpxord %xmm17, %xmm17, %xmm17
    vpxord %xmm18, %xmm18, %xmm18
    vpxord %xmm19, %xmm19, %xmm19

    vpmadd52huq 312(%rsp){1to8}, %zmm0, %zmm15
    vpmadd52huq 312(%rsp){1to8}, %zmm1, %zmm16
    vpmadd52huq 312(%rsp){1to8}, %zmm2, %zmm17
    vpmadd52huq 312(%rsp){1to8}, %zmm3, %zmm18
    vpmadd52huq 312(%rsp){1to8}, %zmm4, %zmm19

    vpmadd52luq %zmm5, %zmm29, %zmm10
    vpmadd52luq %zmm6, %zmm29, %zmm11
    vpmadd52huq %zmm5, %zmm29, %zmm15
    vpmadd52huq %zmm6, %zmm29, %zmm16
    vpmadd52luq %zmm7, %zmm29, %zmm12
    vpmadd52huq %zmm7, %zmm29, %zmm17
    vpmadd52luq %zmm8, %zmm29, %zmm13
    vpmadd52huq %zmm8, %zmm29, %zmm18
    vpmadd52luq %zmm9, %zmm29, %zmm14
    vpmadd52huq %zmm9, %zmm29, %zmm19

    vmovq %xmm10, %xmm30
    vpsrlq $52, %xmm30, %xmm30
    valignq $1, %zmm10, %zmm11, %zmm10
    valignq $1, %zmm11, %zmm12, %zmm11
    valignq $1, %zmm12, %zmm13, %zmm12
    valignq $1, %zmm13, %zmm14, %zmm13
    valignq $1, %zmm14, %zmm23, %zmm14

    vpaddq %zmm30, %zmm15, %zmm15
    vpaddq %zmm15, %zmm10, %zmm10
    vpaddq %zmm16, %zmm11, %zmm11
    vpaddq %zmm17, %zmm12, %zmm12
    vpaddq %zmm18, %zmm13, %zmm13
    vpaddq %zmm19, %zmm14, %zmm14
.endm

.macro PIPE15_BLK8 base
    PIPE15_STEP (\base + 0),  (\base + 8)
    PIPE15_STEP (\base + 8),  (\base + 16)
    PIPE15_STEP (\base + 16), (\base + 24)
    PIPE15_STEP (\base + 24), (\base + 32)
    PIPE15_STEP (\base + 32), (\base + 40)
    PIPE15_STEP (\base + 40), (\base + 48)
    PIPE15_STEP (\base + 48), (\base + 56)
    PIPE15_STEP (\base + 56), (\base + 64)
.endm

.macro PIPE14_BLK8 base, first=0
.if \first
    PIPE14_STEP (\base + 0),  (\base + 8),  %zmm10
.else
    PIPE14_STEP (\base + 0),  (\base + 8),  %zmm30
.endif
    PIPE14_STEP (\base + 8),  (\base + 16), %zmm30
    PIPE14_STEP (\base + 16), (\base + 24), %zmm30
    PIPE14_STEP (\base + 24), (\base + 32), %zmm30
    PIPE14_STEP (\base + 32), (\base + 40), %zmm30
    PIPE14_STEP (\base + 40), (\base + 48), %zmm30
    PIPE14_STEP (\base + 48), (\base + 56), %zmm30
    PIPE14_STEP (\base + 56), (\base + 64), %zmm30
.endm

.globl ifma_asm_pipe15_u40
.type ifma_asm_pipe15_u40, @function
.p2align 6
ifma_asm_pipe15_u40:
    testq %rcx, %rcx
    jz .Lpipe15_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $320, %rsp

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %xmm23, %xmm23, %xmm23

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Lpipe15_loop:
    vpbroadcastq %xmm0, %zmm31
    vpxord %xmm10, %xmm10, %xmm10
    vpxord %xmm11, %xmm11, %xmm11
    vpxord %xmm12, %xmm12, %xmm12
    vpxord %xmm13, %xmm13, %xmm13
    vpxord %xmm14, %xmm14, %xmm14
    vpmadd52luq %zmm31, %zmm0, %zmm10
    vpmadd52luq %zmm31, %zmm1, %zmm11
    vpmadd52luq %zmm31, %zmm2, %zmm12
    vpmadd52luq %zmm31, %zmm3, %zmm13
    vpmadd52luq %zmm31, %zmm4, %zmm14

    PIPE15_BLK8 0
    PIPE15_BLK8 64
    PIPE15_BLK8 128
    PIPE15_BLK8 192
    PIPE15_STEP 256, 264
    PIPE15_STEP 264, 272
    PIPE15_STEP 272, 280
    PIPE15_STEP 280, 288
    PIPE15_STEP 288, 296
    PIPE15_STEP 296, 304
    PIPE15_STEP 304, 312
    PIPE_FINAL  %zmm10

    CARRY_NORM_ASM .Lpipe15_carry_slow
.Lpipe15_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Lpipe15_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Lpipe15_ret:
    ret

.Lpipe15_carry_slow:
    CARRY_NORM_SLOW .Lpipe15_carry_loop
    jmp .Lpipe15_carry_done


.globl ifma_asm_pipe14_u40
.type ifma_asm_pipe14_u40, @function
.p2align 6
ifma_asm_pipe14_u40:
    testq %rcx, %rcx
    jz .Lpipe14_ret
    pushq %rbp
    movq %rsp, %rbp
    andq $-64, %rsp
    subq $320, %rsp

    vmovdqa64 0(%rsi), %zmm5
    vmovdqa64 64(%rsi), %zmm6
    vmovdqa64 128(%rsi), %zmm7
    vmovdqa64 192(%rsi), %zmm8
    vmovdqa64 256(%rsi), %zmm9

    vmovdqa64 0(%rdi), %zmm0
    vmovdqa64 64(%rdi), %zmm1
    vmovdqa64 128(%rdi), %zmm2
    vmovdqa64 192(%rdi), %zmm3
    vmovdqa64 256(%rdi), %zmm4

    vpbroadcastq %rdx, %zmm20
    movabsq $0x000fffffffffffff, %rax
    vpbroadcastq %rax, %zmm21
    notq %rax
    vpbroadcastq %rax, %zmm22
    vpxord %xmm23, %xmm23, %xmm23

    vmovdqa64 %zmm0, 0(%rsp)
    vmovdqa64 %zmm1, 64(%rsp)
    vmovdqa64 %zmm2, 128(%rsp)
    vmovdqa64 %zmm3, 192(%rsp)
    vmovdqa64 %zmm4, 256(%rsp)

.p2align 6
.Lpipe14_loop:
    vpbroadcastq %xmm0, %zmm31
    vpxord %xmm10, %xmm10, %xmm10
    vpxord %xmm11, %xmm11, %xmm11
    vpxord %xmm12, %xmm12, %xmm12
    vpxord %xmm13, %xmm13, %xmm13
    vpxord %xmm14, %xmm14, %xmm14
    vpmadd52luq %zmm31, %zmm0, %zmm10
    vpmadd52luq %zmm31, %zmm1, %zmm11
    vpmadd52luq %zmm31, %zmm2, %zmm12
    vpmadd52luq %zmm31, %zmm3, %zmm13
    vpmadd52luq %zmm31, %zmm4, %zmm14

    PIPE14_BLK8 0, 1
    PIPE14_BLK8 64
    PIPE14_BLK8 128
    PIPE14_BLK8 192
    PIPE14_STEP 256, 264, %zmm30
    PIPE14_STEP 264, 272, %zmm30
    PIPE14_STEP 272, 280, %zmm30
    PIPE14_STEP 280, 288, %zmm30
    PIPE14_STEP 288, 296, %zmm30
    PIPE14_STEP 296, 304, %zmm30
    PIPE14_STEP 304, 312, %zmm30
    PIPE_FINAL  %zmm30

    CARRY_NORM_ASM .Lpipe14_carry_slow
.Lpipe14_carry_done:
    vmovdqa64 %zmm10, %zmm0
    vmovdqa64 %zmm11, %zmm1
    vmovdqa64 %zmm12, %zmm2
    vmovdqa64 %zmm13, %zmm3
    vmovdqa64 %zmm14, %zmm4
    vmovdqa64 %zmm10, 0(%rsp)
    vmovdqa64 %zmm11, 64(%rsp)
    vmovdqa64 %zmm12, 128(%rsp)
    vmovdqa64 %zmm13, 192(%rsp)
    vmovdqa64 %zmm14, 256(%rsp)
    decq %rcx
    jnz .Lpipe14_loop

    vmovdqa64 %zmm0, 0(%rdi)
    vmovdqa64 %zmm1, 64(%rdi)
    vmovdqa64 %zmm2, 128(%rdi)
    vmovdqa64 %zmm3, 192(%rdi)
    vmovdqa64 %zmm4, 256(%rdi)

    movq %rbp, %rsp
    popq %rbp
    vzeroupper
.Lpipe14_ret:
    ret

.Lpipe14_carry_slow:
    CARRY_NORM_SLOW .Lpipe14_carry_loop
    jmp .Lpipe14_carry_done


#endif
.section .note.GNU-stack,"",@progbits
