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

#endif
.section .note.GNU-stack,"",@progbits
