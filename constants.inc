; ============================================================
; constants.inc — Shared constants, macros, and struct offsets
; Neural Network in x86-64 NASM Assembly
; ============================================================

; ─── Network Architecture ────────────────────────────────────
%define INPUT_SIZE    2
%define HIDDEN_SIZE   2
%define OUTPUT_SIZE   1

; ─── Training Hyperparameters ────────────────────────────────
%define EPOCHS        100000
%define PRINT_EVERY   10000

; ─── Float size ──────────────────────────────────────────────
%define SZ            8          ; 64-bit (double) floats

; ─── NeuralNet struct byte offsets ───────────────────────────
;   weights_ih  : INPUT_SIZE  * HIDDEN_SIZE doubles  = 32 bytes
;   weights_ho  : HIDDEN_SIZE * OUTPUT_SIZE doubles  = 16 bytes
;   bias_h      : HIDDEN_SIZE doubles                = 16 bytes
;   bias_o      : OUTPUT_SIZE doubles                =  8 bytes
;   hidden      : HIDDEN_SIZE doubles  (activations) = 16 bytes
;   output      : OUTPUT_SIZE doubles  (activations) =  8 bytes
;   lr          : 1 double (learning rate)           =  8 bytes

%define OFF_WIH    0             ; weights input→hidden
%define OFF_WHO    32            ; weights hidden→output
%define OFF_BH     48            ; biases hidden
%define OFF_BO     64            ; bias  output
%define OFF_HIDDEN 72            ; hidden activations
%define OFF_OUTPUT 88            ; output activation
%define OFF_LR     96            ; learning rate
%define NET_SIZE   104           ; total struct size

; ─── Convenience macros ──────────────────────────────────────
%macro PUSH_REGS 0
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
%endmacro

%macro POP_REGS 0
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
%endmacro
