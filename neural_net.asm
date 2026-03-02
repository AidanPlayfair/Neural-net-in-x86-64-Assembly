; ============================================================
; neural_net.asm — Core neural network routines
;
;  Architecture : 2 inputs → 2 hidden (sigmoid) → 1 output (sigmoid)
;  Training     : Mini-batch stochastic gradient descent
;                 with mean-squared-error loss
;
;  Public API:
;    net_init(net*)               — randomise weights/biases
;    net_forward(net*, input*)    — run forward pass
;    net_backward(net*, input*, target) — backprop + weight update
;    net_loss(net*, target)       — MSE loss  (scalar)
; ============================================================

%include "include/constants.inc"

section .data
    _zero       dq  0.0
    _one        dq  1.0
    _half       dq  0.5
    _lr_default dq  0.1

section .text
    global net_init
    global net_forward
    global net_backward
    global net_loss
    extern sigmoid
    extern sigmoid_deriv
    extern lcg_rand_double

; ─────────────────────────────────────────────────────────────
; net_init(rdi = net*)
;   Fills weights with small random values, biases = 0,
;   learning rate = 0.1
; ─────────────────────────────────────────────────────────────
net_init:
    PUSH_REGS
    mov     r12, rdi                    ; r12 = net*

    ; ── learning rate ──────────────────────────────────────
    movsd   xmm0, [rel _lr_default]
    movsd   [r12 + OFF_LR], xmm0

    ; ── zero biases ────────────────────────────────────────
    xorpd   xmm0, xmm0
    movsd   [r12 + OFF_BH + 0*SZ], xmm0
    movsd   [r12 + OFF_BH + 1*SZ], xmm0
    movsd   [r12 + OFF_BO + 0*SZ], xmm0

    ; ── randomise weights_ih (4 values) ────────────────────
    ; weights_ih[input][hidden] stored row-major
    %assign i 0
    %rep INPUT_SIZE * HIDDEN_SIZE
        call lcg_rand_double
        movsd [r12 + OFF_WIH + i*SZ], xmm0
    %assign i i+1
    %endrep

    ; ── randomise weights_ho (2 values) ────────────────────
    %assign i 0
    %rep HIDDEN_SIZE * OUTPUT_SIZE
        call lcg_rand_double
        movsd [r12 + OFF_WHO + i*SZ], xmm0
    %assign i i+1
    %endrep

    POP_REGS
    ret

; ─────────────────────────────────────────────────────────────
; net_forward(rdi = net*, rsi = input* [2 doubles])
;   Computes hidden activations and output activation.
;   Results stored in net->hidden and net->output.
; ─────────────────────────────────────────────────────────────
net_forward:
    PUSH_REGS
    mov     r12, rdi                    ; net*
    mov     r13, rsi                    ; input*

    ; ── Hidden layer ───────────────────────────────────────
    ; hidden[j] = sigmoid( sum_i(input[i]*W_ih[i][j]) + bias_h[j] )
    xor     r14, r14                    ; j = 0
.hidden_loop:
    cmp     r14, HIDDEN_SIZE
    jge     .hidden_done

    movsd   xmm0, [r12 + OFF_BH + r14*SZ]   ; acc = bias_h[j]

    xor     r15, r15                    ; i = 0
.ih_loop:
    cmp     r15, INPUT_SIZE
    jge     .ih_done

    ; index into weights_ih: [i * HIDDEN_SIZE + j]
    mov     rax, r15
    imul    rax, HIDDEN_SIZE
    add     rax, r14                    ; rax = i*HIDDEN + j
    movsd   xmm1, [r13 + r15*SZ]       ; input[i]
    movsd   xmm2, [r12 + OFF_WIH + rax*SZ]  ; W_ih[i][j]
    mulsd   xmm1, xmm2
    addsd   xmm0, xmm1                  ; acc += input[i]*W[i][j]

    inc     r15
    jmp     .ih_loop
.ih_done:
    ; xmm0 = pre-activation for hidden[j]
    call    sigmoid
    movsd   [r12 + OFF_HIDDEN + r14*SZ], xmm0

    inc     r14
    jmp     .hidden_loop
.hidden_done:

    ; ── Output layer ───────────────────────────────────────
    ; output[0] = sigmoid( sum_j(hidden[j]*W_ho[j][0]) + bias_o )
    movsd   xmm0, [r12 + OFF_BO]            ; acc = bias_o

    xor     r14, r14                    ; j = 0
.ho_loop:
    cmp     r14, HIDDEN_SIZE
    jge     .ho_done
    movsd   xmm1, [r12 + OFF_HIDDEN + r14*SZ]   ; hidden[j]
    movsd   xmm2, [r12 + OFF_WHO    + r14*SZ]   ; W_ho[j]
    mulsd   xmm1, xmm2
    addsd   xmm0, xmm1
    inc     r14
    jmp     .ho_loop
.ho_done:
    call    sigmoid
    movsd   [r12 + OFF_OUTPUT], xmm0

    POP_REGS
    ret

; ─────────────────────────────────────────────────────────────
; net_backward(rdi = net*, rsi = input*, xmm0 = target)
;   Backpropagates error and updates all weights/biases.
;   Must be called AFTER net_forward.
;
;   Algorithm (MSE):
;     delta_o  = (target - output) * sigmoid'(output)
;     delta_h[j] = delta_o * W_ho[j] * sigmoid'(hidden[j])
;     W_ho[j]  += lr * delta_o * hidden[j]
;     bias_o   += lr * delta_o
;     W_ih[i][j] += lr * delta_h[j] * input[i]
;     bias_h[j]  += lr * delta_h[j]
; ─────────────────────────────────────────────────────────────
net_backward:
    PUSH_REGS
    sub     rsp, 32                     ; local: delta_o(8), delta_h[2](16)
    ; rsp+0  = delta_o
    ; rsp+8  = delta_h[0]
    ; rsp+16 = delta_h[1]

    mov     r12, rdi                    ; net*
    mov     r13, rsi                    ; input*
    movsd   [rsp+24], xmm0             ; save target

    ; ── Compute delta_o ────────────────────────────────────
    movsd   xmm0, [rsp+24]             ; target
    movsd   xmm1, [r12 + OFF_OUTPUT]   ; output
    subsd   xmm0, xmm1                 ; error = target - output

    movsd   xmm1, [r12 + OFF_OUTPUT]   ; pass output to sigmoid'
    movsd   [rsp+24], xmm0             ; stash error
    movsd   xmm0, xmm1
    call    sigmoid_deriv               ; xmm0 = output*(1-output)
    movsd   xmm1, [rsp+24]             ; restore error
    mulsd   xmm0, xmm1                 ; delta_o = error * sig'(out)
    movsd   [rsp+0], xmm0              ; store delta_o

    ; ── Compute delta_h[j] ─────────────────────────────────
    xor     r14, r14
.dh_loop:
    cmp     r14, HIDDEN_SIZE
    jge     .dh_done

    ; sigmoid'(hidden[j])
    movsd   xmm0, [r12 + OFF_HIDDEN + r14*SZ]
    call    sigmoid_deriv               ; xmm0 = sig'(hidden[j])

    movsd   xmm1, [rsp+0]              ; delta_o
    movsd   xmm2, [r12 + OFF_WHO + r14*SZ]  ; W_ho[j]
    mulsd   xmm1, xmm2                 ; delta_o * W_ho[j]
    mulsd   xmm0, xmm1                 ; * sig'(hidden[j])
    movsd   [rsp + 8 + r14*SZ], xmm0  ; delta_h[j]

    inc     r14
    jmp     .dh_loop
.dh_done:

    movsd   xmm0, [r12 + OFF_LR]
    movsd   [rsp+24], xmm0             ; stash lr

    ; ── Update W_ho and bias_o ─────────────────────────────
    xor     r14, r14
.wh_loop:
    cmp     r14, HIDDEN_SIZE
    jge     .wh_done

    movsd   xmm0, [rsp+24]             ; lr
    movsd   xmm1, [rsp+0]              ; delta_o
    mulsd   xmm0, xmm1                 ; lr * delta_o
    movsd   xmm1, [r12 + OFF_HIDDEN + r14*SZ]   ; hidden[j]
    mulsd   xmm0, xmm1                 ; lr * delta_o * hidden[j]
    addsd   xmm0, [r12 + OFF_WHO + r14*SZ]
    movsd   [r12 + OFF_WHO + r14*SZ], xmm0

    inc     r14
    jmp     .wh_loop
.wh_done:

    ; bias_o += lr * delta_o
    movsd   xmm0, [rsp+24]
    mulsd   xmm0, [rsp+0]
    addsd   xmm0, [r12 + OFF_BO]
    movsd   [r12 + OFF_BO], xmm0

    ; ── Update W_ih and bias_h ─────────────────────────────
    xor     r14, r14                    ; j = hidden index
.wih_j_loop:
    cmp     r14, HIDDEN_SIZE
    jge     .wih_done

    ; bias_h[j] += lr * delta_h[j]
    movsd   xmm0, [rsp+24]
    movsd   xmm1, [rsp + 8 + r14*SZ]  ; delta_h[j]
    mulsd   xmm0, xmm1
    addsd   xmm0, [r12 + OFF_BH + r14*SZ]
    movsd   [r12 + OFF_BH + r14*SZ], xmm0

    xor     r15, r15                    ; i = input index
.wih_i_loop:
    cmp     r15, INPUT_SIZE
    jge     .wih_i_done

    ; W_ih[i][j] += lr * delta_h[j] * input[i]
    movsd   xmm0, [rsp+24]
    movsd   xmm1, [rsp + 8 + r14*SZ]  ; delta_h[j]
    mulsd   xmm0, xmm1
    movsd   xmm1, [r13 + r15*SZ]      ; input[i]
    mulsd   xmm0, xmm1

    mov     rax, r15
    imul    rax, HIDDEN_SIZE
    add     rax, r14
    addsd   xmm0, [r12 + OFF_WIH + rax*SZ]
    movsd   [r12 + OFF_WIH + rax*SZ], xmm0

    inc     r15
    jmp     .wih_i_loop
.wih_i_done:

    inc     r14
    jmp     .wih_j_loop
.wih_done:

    add     rsp, 32
    POP_REGS
    ret

; ─────────────────────────────────────────────────────────────
; net_loss(rdi = net*, xmm0 = target) → xmm0 = MSE loss
;   loss = 0.5 * (target - output)^2
; ─────────────────────────────────────────────────────────────
net_loss:
    movsd   xmm1, [rdi + OFF_OUTPUT]
    subsd   xmm0, xmm1                 ; target - output
    mulsd   xmm0, xmm0                 ; squared
    mulsd   xmm0, [rel _half]          ; * 0.5
    ret
