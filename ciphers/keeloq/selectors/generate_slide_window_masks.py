#!/usr/bin/env python3
"""Generate Y^(32) input-mask selector lists for the linear-slide window study.

At step 0 of Bogdanov's correlation step (eprint 2007/055, Sec. 3.1) the attacker
guessing K'=(k_15..k_0) can evaluate only bits 0..15 of Y^(32) (they are bits
16..31 of Y^(16)) plus bit 16, which equals c_0 XOR k_16.  Bits 17..31 need
k_17..k_31 and are not available.  The Y^(64) side is the ciphertext and is
unrestricted, so the sweep fixes the input mask and lets the FWHT rank every
output mask.

Masks containing bit 16 are searched one Hamming weight deeper because those are
the ones that can yield k_16, as in Bogdanov's own relation 0x00010203.
"""
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent

LOW = range(16)          # bits computable from the plaintext and the K' guess
BIT16 = 1 << 16          # equals c_0 XOR k_16

def subsets(maxw):
    for w in range(maxw + 1):
        for c in combinations(LOW, w):
            yield sum(1 << b for b in c)

with_bit16 = sorted(BIT16 | s for s in subsets(3))   # weight <= 4 overall
without    = sorted(s for s in subsets(4) if s)      # weight <= 4 overall

assert 0x00010203 in with_bit16, "Bogdanov's own mask must be in the set"
assert len(with_bit16) == 697 and len(without) == 2516

with open(HERE / "slide-window-step0.txt", "w") as fh:
    fh.write("# Y^(32) input masks inside the step-0 window of Bogdanov's linear\n"
             "# slide attack: support contained in bits 0..16.\n"
             "# Every mask of Hamming weight 1..4 supported on bits 0..16 (3213 masks).\n"
             "# Contains 0x00010203, Bogdanov's own mask, as a control.\n")
    for m in with_bit16 + without:
        fh.write(f"0x{m:08x}\n")

with open(HERE / "slide-window-controls.txt", "w") as fh:
    fh.write("# Pipeline check.  Expected best |correlation| over all output masks,\n"
             "# 32 cycles, from prior runs and independent Monte Carlo:\n"
             "#   0x00000001 -> 0x00110308 at 2^-5   (recorded, linear-r32-k20-gpu-hw1-rms-fixed-input)\n"
             "#   0x00010203 -> 0x00000001 at 2^-2   (Bogdanov, inside the window)\n"
             "#   0x00110201 -> 0x00000001 at 2^-1   (ours, uses bit 20: OUTSIDE the window)\n"
             "#   0x00800000 -> 0x00800881 at 2^-1   (ours, uses bit 23: OUTSIDE the window)\n"
             "0x00000001\n0x00010203\n0x00110201\n0x00800000\n")

print(f"slide-window-step0.txt   {len(with_bit16) + len(without)} masks")
print(f"slide-window-controls.txt   4 masks")
