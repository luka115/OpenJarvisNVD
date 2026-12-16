"""Linux inference pressure checks. No sampler remains active between calls."""

import asyncio
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from openjarvis.host_metrics import gpu

MIB = 2**20


class Pressure(RuntimeError):
    """The current inference budget is unsafe."""


@dataclass(frozen=True)
class Limits:
    start_ram: int = 2200
    start_vram: int = 3072
    warn_ram: int = 1100
    stop_ram: int = 550
    stop_vram: int = 192
    full_psi: float = 8
    swap_mib_s: float = 16
    sustained_s: float = 3
    interval: float = 0.5

    def __post_init__(self):
        if any(not math.isfinite(v) or v <= 0 for v in vars(self).values()):
            raise ValueError("Limits must be finite positive numbers")
        if (
            not self.start_ram >= self.warn_ram >= self.stop_ram
            or self.stop_vram > self.start_vram
        ):
            raise ValueError("Inconsistent headroom thresholds")


def optional(fn):
    try:
        return fn()
    except (OSError, ValueError, IndexError, NotImplementedError, psutil.Error):
        return None


def psi():
    for line in Path("/proc/pressure/memory").read_text().splitlines():
        if line.startswith("full "):
            return float(line.split()[1].split("=")[1])
    return None


def sample():
    ram = optional(psutil.virtual_memory)
    swap = optional(psutil.swap_memory)
    cards = optional(gpu) or []
    card = max(cards, key=lambda c: c["vram_total_bytes"] or 0, default={})
    total, used = card.get("vram_total_bytes"), card.get("vram_used_bytes")
    return dict(
        t=time.monotonic(),
        ram=ram.available / MIB if ram else None,
        swap=swap.used / MIB if swap else None,
        paging=(swap.sin + swap.sout) / MIB if swap else None,
        full=optional(psi),
        cpu=optional(psutil.cpu_percent),
        gpu=card.get("busy_percent"),
        vram=used / MIB if used is not None else None,
        free_vram=(total - used) / MIB if total and used is not None else None,
    )


class Guard:
    def __init__(self, limits=Limits()):
        self.limits = limits
        self.samples = []
        self.since = None
        self.warned = False

    def check(self, s, cold=False):
        limits = self.limits
        prev = self.samples[-1] if self.samples else None
        rate = None
        if prev and None not in (prev["paging"], s["paging"]) and s["t"] > prev["t"]:
            rate = max(0, s["paging"] - prev["paging"]) / (s["t"] - prev["t"])
        s["swap_mib_s"] = rate
        self.samples.append(s)
        ram, free, full = s["ram"], s["free_vram"], s["full"] or 0
        if ram is None:
            raise Pressure("RAM telemetry unavailable")
        if cold and (
            ram < limits.start_ram or (free is not None and free < limits.start_vram)
        ):
            raise Pressure("Insufficient cold-start headroom")
        danger = (
            ram < limits.stop_ram
            or full >= limits.full_psi
            or (free is not None and free < limits.stop_vram)
            or (ram < limits.warn_ram and (rate or 0) >= limits.swap_mib_s)
        )
        if (
            danger
            or ram < limits.warn_ram
            or full >= limits.full_psi / 2
            or (rate or 0) >= limits.swap_mib_s
            or (free is not None and free < 2 * limits.stop_vram)
        ):
            if not self.warned:
                print("Warning: limited resources or memory stalls", file=sys.stderr)
                self.warned = True
        if not danger:
            self.since = None
        elif self.since is None:
            self.since = s["t"]
        elif s["t"] - self.since >= limits.sustained_s:
            raise Pressure("Sustained memory or VRAM pressure")
        return danger

    async def run(self, request, cold=False):
        while self.check(sample(), cold):
            await asyncio.sleep(self.limits.interval)
        task = asyncio.create_task(request())
        try:
            while not task.done():
                await asyncio.wait([task], timeout=self.limits.interval)
                self.check(sample())
            return task.result()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
