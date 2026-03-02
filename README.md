# Neural Network in x86-64 Assembly

A fully hand-written, from-scratch neural network implemented in **NASM x86-64 assembly** — no C helpers, no libraries beyond `libc`/`libm` for `printf` and `exp`.

## Architecture

```
Inputs (2)  →  Hidden Layer (2, sigmoid)  →  Output (1, sigmoid)
```

- **Problem**: XOR  
- **Loss**: Mean Squared Error (MSE)  
- **Optimiser**: Stochastic Gradient Descent (full-batch)  
- **Epochs**: 100,000  
- **Learning Rate**: 0.1  

## Repository Layout

```
neural-network-asm/
├── include/
│   └── constants.inc      # Network dimensions, struct offsets, macros
├── src/
│   ├── math_utils.asm     # sigmoid, sigmoid_deriv, LCG random
│   ├── neural_net.asm     # init, forward pass, backward pass, loss
│   └── main.asm           # Training loop & pretty-printed results
├── Makefile
└── README.md
```

## How It Works

### NeuralNet Struct (in memory)

| Field         | Offset | Size    | Description                    |
|---------------|--------|---------|--------------------------------|
| `weights_ih`  | 0      | 32 B    | Input → Hidden weights (2×2)   |
| `weights_ho`  | 32     | 16 B    | Hidden → Output weights (2×1)  |
| `bias_h`      | 48     | 16 B    | Hidden biases                  |
| `bias_o`      | 64     |  8 B    | Output bias                    |
| `hidden`      | 72     | 16 B    | Hidden layer activations       |
| `output`      | 88     |  8 B    | Output activation              |
| `lr`          | 96     |  8 B    | Learning rate                  |

All values are 64-bit IEEE 754 doubles.

### Forward Pass

```
for each hidden neuron j:
    hidden[j] = σ( Σᵢ input[i] × W_ih[i][j]  +  bias_h[j] )

output = σ( Σⱼ hidden[j] × W_ho[j]  +  bias_o )
```

### Backward Pass (Backpropagation)

```
δ_out    = (target − output) × σ′(output)
δ_h[j]   = δ_out × W_ho[j]  × σ′(hidden[j])

W_ho[j]    += lr × δ_out  × hidden[j]
bias_o     += lr × δ_out
W_ih[i][j] += lr × δ_h[j] × input[i]
bias_h[j]  += lr × δ_h[j]
```

Where `σ′(x) = x(1 − x)` (derivative of sigmoid using the already-activated value).

## Requirements

| Tool    | Version  | Purpose              |
|---------|----------|----------------------|
| `nasm`  | ≥ 2.14   | Assembler            |
| `ld`    | (GNU)    | Linker               |
| `libc`  | any      | `printf`, `exp`      |
| Linux   | x86-64   | Platform             |

Install on Debian/Ubuntu:
```bash
sudo apt install nasm binutils
```

## Build & Run

```bash
make          # assemble + link
make run      # build and execute
make disasm   # view Intel-syntax disassembly
make clean    # remove build artefacts
```

## Expected Output

```
╔════════════════════════════════════╗
║  Simple Neural Network in Assembly  ║
║       Training on XOR Problem       ║
╚════════════════════════════════════╝
Epoch      0  |  Total Loss: 1.032847
Epoch  10000  |  Total Loss: 0.421033
Epoch  20000  |  Total Loss: 0.156894
...
Epoch  90000  |  Total Loss: 0.018762
────────────────────────────────────────

  Input A | Input B | Target | Prediction
──────────┼─────────┼────────┼────────────
    0.0   |    0.0  |  0.0   |   0.0412
    0.0   |    1.0  |  1.0   |   0.9601
    1.0   |    0.0  |  1.0   |   0.9598
    1.0   |    1.0  |  0.0   |   0.0389

Training complete after 100000 epochs.
```

## Key Assembly Concepts Used

- **SSE2 / scalar double** instructions (`movsd`, `addsd`, `mulsd`, `divsd`, `subsd`) for all floating-point arithmetic.  
- **x86-64 System V ABI** calling convention — integer args in `rdi/rsi/rdx/rcx`, FP args in `xmm0–xmm7`, callee-saves `rbx/r12–r15/rbp`.  
- **`rel`-relative addressing** for position-independent data references.  
- **`%rep` / `%assign`** NASM macros to unroll weight-init loops at assemble time.  
- **Stack alignment** maintained to 16 bytes before every `call`.  
- **Linux `syscall`** (number 60) for clean process exit.

## Extending the Network

To change the network size, edit `include/constants.inc`:

```nasm
%define INPUT_SIZE   3   ; e.g. 3 inputs
%define HIDDEN_SIZE  4   ; e.g. 4 hidden neurons
```

Recompile with `make clean && make`.

## License

MIT — see [LICENSE](LICENSE)
