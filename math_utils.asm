; ============================================================
; math_utils.asm — Sigmoid, its derivative, and LCG random
; ============================================================
;
;  sigmoid(x)        = 1 / (1 + exp(-x))     → xmm0 in/out
;  sigmoid_deriv(x)  = x * (1 - x)           → xmm0 in/out
;                      (x is already-activated output)
;  lcg_rand_double() → xmm0  range (-1, 1)
; ============================================================

%include "include/constants.inc"

section .data
    _one        dq  1.0
    _neg_one    dq -1.0
    _two        dq  2.0
    _lcg_seed   dq  123456789          ; LCG seed (mutable)
    _lcg_a      dq  6364136223846793005
    _lcg_c      dq  1442695040888963407
    _lcg_scale  dq  0x3FE0000000000000  ; 0.5 as double

section .text
    global sigmoid
    global sigmoid_deriv
    global lcg_rand_double
    extern exp                          ; from libm / libc

; ─────────────────────────────────────────────────────────────
; sigmoid(double x) → double
;   in : xmm0 = x
;   out: xmm0 = 1 / (1 + exp(-x))
; ─────────────────────────────────────────────────────────────
sigmoid:
    sub     rsp, 8                      ; align stack to 16 bytes
    xorpd   xmm1, xmm1
    subsd   xmm1, xmm0                  ; xmm1 = -x
    movsd   xmm0, xmm1
    call    exp                         ; xmm0 = exp(-x)
    addsd   xmm0, [rel _one]            ; xmm0 = 1 + exp(-x)
    movsd   xmm1, [rel _one]
    divsd   xmm1, xmm0                  ; xmm1 = 1 / (1+exp(-x))
    movsd   xmm0, xmm1
    add     rsp, 8
    ret

; ─────────────────────────────────────────────────────────────
; sigmoid_deriv(double activated) → double
;   in : xmm0 = σ(x)  (already passed through sigmoid)
;   out: xmm0 = σ(x) * (1 - σ(x))
; ─────────────────────────────────────────────────────────────
sigmoid_deriv:
    movsd   xmm1, [rel _one]
    subsd   xmm1, xmm0                  ; xmm1 = 1 - s
    mulsd   xmm0, xmm1                  ; xmm0 = s * (1 - s)
    ret

; ─────────────────────────────────────────────────────────────
; lcg_rand_double() → double  in range (-1.0, 1.0)
;   Uses a 64-bit Linear Congruential Generator
; ─────────────────────────────────────────────────────────────
lcg_rand_double:
    mov     rax, [rel _lcg_seed]
    mov     rcx, [rel _lcg_a]
    imul    rax, rcx
    add     rax, [rel _lcg_c]
    mov     [rel _lcg_seed], rax        ; update seed

    ; Convert top 52 bits to a double in [1.0, 2.0)
    shr     rax, 12                     ; keep 52-bit mantissa
    mov     rcx, 0x3FF0000000000000     ; exponent for 1.0
    or      rax, rcx                    ; embed exponent
    movq    xmm0, rax                   ; xmm0 ∈ [1.0, 2.0)

    ; Map to (-1.0, 1.0): val = (raw - 1.0) * 2 - 1
    subsd   xmm0, [rel _one]            ; [0, 1)
    mulsd   xmm0, [rel _two]            ; [0, 2)
    subsd   xmm0, [rel _one]            ; (-1, 1)
    ret
