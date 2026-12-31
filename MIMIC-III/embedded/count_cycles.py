"""Cycle estimate for a Cortex-M4F from executed basic blocks.

The firmware functions run in the Unicorn emulator. Every executed block is
counted and its instructions are priced with the timings of the Cortex-M4
Technical Reference Manual (ARM DDI 0439): zero wait states, no stalls between
instructions, pipeline refill of 2 cycles. This is an estimate, not a
measurement on a chip.
"""
import struct
import sys
from collections import Counter

import numpy as np
from capstone import CS_ARCH_ARM, CS_MODE_MCLASS, CS_MODE_THUMB, Cs
from elftools.elf.elffile import ELFFile
from unicorn import UC_ARCH_ARM, UC_HOOK_BLOCK, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
from unicorn.arm_const import (UC_ARM_REG_FPEXC, UC_ARM_REG_LR, UC_ARM_REG_PC, UC_ARM_REG_R0, UC_ARM_REG_R1,
                               UC_ARM_REG_S0, UC_ARM_REG_SP, UC_CPU_ARM_CORTEX_M4)

REFILL = 2


CODES = ("eq", "ne", "lt", "gt", "le", "ge", "hi", "ls", "hs", "lo", "mi", "pl", "cs", "cc", "vs", "vc")


def is_conditional(m):
    return m in ("cbz", "cbnz") or (m[0] == "b" and m[1:] in CODES)


def price(ins):
    """Cycles of one instruction; a taken conditional branch is added by the caller."""
    m, ops = ins.mnemonic.split(".")[0], ins.op_str
    if is_conditional(m):
        return 1
    listed = lambda: sum(1 if "-" not in part else abs(int(part.split("-")[1].strip(" sdr}")) - int(part.split("-")[0].strip(" {sdr"))) + 1
                         for part in ops[ops.index("{") + 1:ops.index("}")].split(",")) if "{" in ops else 1
    base = m[:-2] if m[-2:] in CODES and m not in ("vmls", "muls", "vcvt") else m
    if base.startswith("vdiv") or base.startswith("vsqrt"):
        return 14
    if base.startswith(("vmla", "vmls", "vnmla", "vnmls", "vfma", "vfms", "vfnma", "vfnms")):
        return 3
    if base in ("vldr", "vstr"):
        return 3 if ops.startswith("d") else 2
    if base.startswith(("vldm", "vstm", "vpush", "vpop")):
        return 1 + listed() * (2 if "d" in ops[ops.index("{"):] else 1)
    if base.startswith("vmov") and ops.count(",") >= 2:
        return 2
    if base.startswith("v"):
        return 1
    if base in ("udiv", "sdiv"):
        return 12
    if base in ("ldrd", "strd"):
        return 3
    if base.startswith("ldr"):
        return 2 + (REFILL + 1 if ops.startswith("pc") else 0)
    if base.startswith("str"):
        return 2
    if base.startswith(("ldm", "stm", "push", "pop")):
        return 1 + listed() + (REFILL if "pc" in ops else 0)
    if base in ("b", "bl", "bx", "blx"):
        return 1 + REFILL
    if base in ("tbb", "tbh"):
        return 2 + REFILL
    return 1


class Board:
    def __init__(self, path):
        elf = ELFFile(open(path, "rb"))
        self.symbol = {s.name: s["st_value"] for s in elf.get_section_by_name(".symtab").iter_symbols()}
        u = self.u = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
        u.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4)
        u.mem_map(0x08000000, 1 << 20)
        u.mem_map(0x20000000, 128 << 10)
        u.mem_map(0xE000E000, 0x1000)
        for s in elf.iter_segments():
            if s["p_type"] == "PT_LOAD" and s["p_filesz"]:
                u.mem_write(s["p_paddr"], s.data())
                u.mem_write(s["p_vaddr"], s.data())
        u.mem_write(0xE000ED88, struct.pack("<I", 0xF << 20))
        u.reg_write(UC_ARM_REG_FPEXC, 0x40000000)
        self.dis, self.cost = Cs(CS_ARCH_ARM, CS_MODE_THUMB | CS_MODE_MCLASS), {}
        self.runs, self.jumps, self.last = Counter(), Counter(), None
        u.hook_add(UC_HOOK_BLOCK, self._block)

    def _block(self, u, address, size, _):
        self.runs[address, size] += 1
        if self.last and sum(self.last) != address:
            self.jumps[self.last] += 1                     # that block ended with a taken branch
        self.last = address, size

    def _price(self, address, size):
        n = c = 0
        conditional = False
        for i in self.dis.disasm(bytes(self.u.mem_read(address, size)), address):
            n, c, conditional = n + 1, c + price(i), is_conditional(i.mnemonic.split(".")[0])
        assert n, hex(address)
        return n, c, conditional

    def call(self, name, r0, r1=None):
        """Instructions and cycles of one call; returns also s0."""
        u, stop = self.u, 0x080FFFF0
        self.runs.clear(), self.jumps.clear()
        self.last = None
        u.reg_write(UC_ARM_REG_SP, 0x20020000 - 64)
        u.reg_write(UC_ARM_REG_R0, r0)
        if r1 is not None:
            u.reg_write(UC_ARM_REG_R1, r1)
        u.reg_write(UC_ARM_REG_LR, stop | 1)
        u.emu_start(self.symbol[name] | 1, stop)
        n = c = 0
        for (address, size), k in self.runs.items():
            key = address, size
            if key not in self.cost:
                self.cost[key] = self._price(address, size)
            i, cycles, conditional = self.cost[key]
            n, c = n + k * i, c + k * cycles
            if conditional:
                c += REFILL * self.jumps[key]
        return n, c, struct.unpack("<f", struct.pack("<I", u.reg_read(UC_ARM_REG_S0) & 0xFFFFFFFF))[0]


FEATURES = ("af_time_features", "af_peak_features", "af_sample_entropy", "af_ar_features", "af_hilbert_features", "af_welch_features")


def run(path, epoch, cnn=False):
    """{stage: (instructions, cycles)} and the probability for one raw epoch."""
    b = Board(path)
    x, f = b.symbol["x"], b.symbol["f"]
    b.u.mem_write(x, np.asarray(epoch, np.float32).tobytes())
    out = {"af_filter": b.call("af_filter", x)[:2]}
    for stage in ("af_cnn_input",) if cnn else FEATURES:
        out[stage] = b.call(stage, x, f)[:2]
    n, c, p = b.call("af_model", f)
    out["af_model"] = n, c
    return out, p


if __name__ == "__main__":
    e = np.fromfile(sys.argv[2], np.float32)[:3750]
    print(run(sys.argv[1], e, "CNN" in sys.argv[1]))
