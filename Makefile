# ============================================================
# Makefile — Neural Network in x86-64 NASM Assembly
# ============================================================
# Requires:  nasm >= 2.14, ld (binutils), libc / libm
#
# Targets:
#   make          — build the binary (./nn)
#   make run      — build and run
#   make clean    — remove build artefacts
#   make disasm   — disassemble the linked binary
# ============================================================

ASM      := nasm
LD       := ld
OBJDUMP  := objdump

ASMFLAGS := -f elf64 -g -F dwarf -I .
LDFLAGS  := -dynamic-linker /lib64/ld-linux-x86-64.so.2 \
            -lc -lm

SRCDIR   := src
OBJDIR   := build
TARGET   := nn

SRCS     := $(SRCDIR)/math_utils.asm \
            $(SRCDIR)/neural_net.asm  \
            $(SRCDIR)/main.asm

OBJS     := $(patsubst $(SRCDIR)/%.asm, $(OBJDIR)/%.o, $(SRCS))

# ── Default target ───────────────────────────────────────────
.PHONY: all run clean disasm

all: $(TARGET)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(OBJDIR)/%.o: $(SRCDIR)/%.asm | $(OBJDIR)
	$(ASM) $(ASMFLAGS) -o $@ $<

$(TARGET): $(OBJS)
	$(LD) -o $@ $^ $(LDFLAGS)
	@echo ""
	@echo "  Build successful → ./$(TARGET)"
	@echo ""

run: all
	./$(TARGET)

disasm: all
	$(OBJDUMP) -d -M intel $(TARGET) | less

clean:
	rm -rf $(OBJDIR) $(TARGET)
