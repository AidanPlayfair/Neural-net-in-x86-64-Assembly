; ============================================================
; main.asm — Entry point: trains the network on the XOR problem
;
;   XOR truth table:
;     0 XOR 0 = 0
;     0 XOR 1 = 1
;     1 XOR 0 = 1
;     1 XOR 1 = 0
;
;   The network is a 2→2→1 fully-connected MLP.
;   After training it prints predictions for all 4 inputs.
; ============================================================

%include "include/constants.inc"

; ─── Reserve space for NeuralNet struct on BSS ───────────────
section .bss
    net         resb NET_SIZE

; ─── Training data (4 samples × 2 inputs, 4 targets) ─────────
section .data
    ; XOR inputs  [sample][input]
    td_inputs:
        dq 0.0, 0.0     ; 0 XOR 0
        dq 0.0, 1.0     ; 0 XOR 1
        dq 1.0, 0.0     ; 1 XOR 0
        dq 1.0, 1.0     ; 1 XOR 1

    ; XOR targets
    td_targets:
        dq 0.0
        dq 1.0
        dq 1.0
        dq 0.0

    NUM_SAMPLES equ 4

    ; ── Format strings ─────────────────────────────────────
    fmt_header      db  "╔════════════════════════════════════╗", 10
                    db  "║  Simple Neural Network in Assembly  ║", 10
                    db  "║       Training on XOR Problem       ║", 10
                    db  "╚════════════════════════════════════╝", 10, 0

    fmt_epoch       db  "Epoch %6d  |  Total Loss: %.6f", 10, 0
    fmt_div         db  "────────────────────────────────────────", 10, 0
    fmt_result_hdr  db  10, "  Input A | Input B | Target | Prediction", 10
                    db  "──────────┼─────────┼────────┼────────────", 10, 0
    fmt_result_row  db  "  %5.1f   |  %5.1f  |  %.1f   |   %.4f", 10, 0
    fmt_done        db  10, "Training complete after %d epochs.", 10, 0

section .text
    global _start
    extern printf
    extern net_init
    extern net_forward
    extern net_backward
    extern net_loss

; ─────────────────────────────────────────────────────────────
; _start — program entry
; ─────────────────────────────────────────────────────────────
_start:
    ; ── Print header ───────────────────────────────────────
    lea     rdi, [rel fmt_header]
    xor     eax, eax
    call    printf

    ; ── Initialise network ─────────────────────────────────
    lea     rdi, [rel net]
    call    net_init

    ; ── Training loop ──────────────────────────────────────
    ; r12 = epoch counter
    xor     r12, r12

.epoch_loop:
    cmp     r12, EPOCHS
    jge     .training_done

    ; Accumulate total loss for this epoch
    xorpd   xmm15, xmm15               ; xmm15 = total_loss = 0.0

    ; Inner loop over all training samples (r13 = sample idx)
    xor     r13, r13
.sample_loop:
    cmp     r13, NUM_SAMPLES
    jge     .sample_done

    ; Compute pointer to input[r13]
    lea     rdi, [rel net]
    lea     rsi, [rel td_inputs]
    mov     rax, r13
    imul    rax, INPUT_SIZE * SZ
    add     rsi, rax
    call    net_forward

    ; Fetch target
    lea     rax, [rel td_targets]
    movsd   xmm0, [rax + r13*SZ]       ; xmm0 = target

    ; Accumulate loss
    push    xmm0                        ; NASM trick: use rsp to save xmm
    sub     rsp, 8
    movsd   [rsp], xmm0
    lea     rdi, [rel net]
    movsd   xmm0, [rsp]
    add     rsp, 8
    pop     xmm0
    ; Actually: just save target in a stack slot properly
    sub     rsp, 16
    movsd   [rsp], xmm0                ; save target
    lea     rdi, [rel net]
    movsd   xmm0, [rsp]
    call    net_loss                    ; xmm0 = loss for this sample
    addsd   xmm15, xmm0                ; total_loss += loss

    ; Backpropagate
    lea     rdi, [rel net]
    lea     rsi, [rel td_inputs]
    mov     rax, r13
    imul    rax, INPUT_SIZE * SZ
    add     rsi, rax
    movsd   xmm0, [rsp]                ; target
    add     rsp, 16
    call    net_backward

    inc     r13
    jmp     .sample_loop
.sample_done:

    ; Print progress every PRINT_EVERY epochs
    mov     rax, r12
    xor     rdx, rdx
    mov     rcx, PRINT_EVERY
    div     rcx
    test    rdx, rdx
    jnz     .skip_print

    ; printf("Epoch %d  Loss: %.6f\n", epoch, total_loss)
    lea     rdi, [rel fmt_epoch]
    mov     rsi, r12
    movsd   xmm0, xmm15
    mov     eax, 1
    call    printf

.skip_print:
    inc     r12
    jmp     .epoch_loop

.training_done:
    ; ── Final results ──────────────────────────────────────
    lea     rdi, [rel fmt_div]
    xor     eax, eax
    call    printf

    lea     rdi, [rel fmt_result_hdr]
    xor     eax, eax
    call    printf

    xor     r13, r13
.result_loop:
    cmp     r13, NUM_SAMPLES
    jge     .result_done

    ; Forward pass for sample r13
    lea     rdi, [rel net]
    lea     rsi, [rel td_inputs]
    mov     rax, r13
    imul    rax, INPUT_SIZE * SZ
    add     rsi, rax
    call    net_forward

    ; Load input A, input B, target, prediction
    lea     rax, [rel td_inputs]
    mov     rcx, r13
    imul    rcx, INPUT_SIZE * SZ
    movsd   xmm0, [rax + rcx + 0*SZ]      ; input[0]
    movsd   xmm1, [rax + rcx + 1*SZ]      ; input[1]

    lea     rax, [rel td_targets]
    movsd   xmm2, [rax + r13*SZ]           ; target

    lea     rax, [rel net]
    movsd   xmm3, [rax + OFF_OUTPUT]       ; prediction

    lea     rdi, [rel fmt_result_row]
    mov     eax, 4
    call    printf

    inc     r13
    jmp     .result_loop
.result_done:

    lea     rdi, [rel fmt_done]
    mov     rsi, EPOCHS
    xor     eax, eax
    call    printf

    ; ── Exit syscall ───────────────────────────────────────
    mov     eax, 60
    xor     edi, edi
    syscall
