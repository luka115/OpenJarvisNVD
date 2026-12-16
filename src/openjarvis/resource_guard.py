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
        self.warned = set()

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

        def triggers(critical):
            reasons = {}
            minimum = limits.stop_ram if critical else limits.warn_ram
            if ram < minimum:
                reasons["ram"] = f"available RAM {ram:.1f} < {minimum} MiB"
            threshold = limits.full_psi if critical else limits.full_psi / 2
            if full >= threshold:
                reasons["psi"] = f"memory full PSI avg10 {full:.2f}% >= {threshold}%"
            minimum = limits.stop_vram if critical else 2 * limits.stop_vram
            if free is not None and free < minimum:
                reasons["vram"] = f"GPU-wide free VRAM {free:.1f} < {minimum} MiB"
            if (rate or 0) >= limits.swap_mib_s and (
                not critical or ram < limits.warn_ram
            ):
                reasons["paging"] = (
                    f"swap activity {rate:.1f} >= {limits.swap_mib_s} "
                    f"MiB/s, available RAM {ram:.1f} MiB"
                )
                if critical:
                    reasons["paging"] += f" < {limits.warn_ram} MiB"
            return reasons

        if cold:
            failures = []
            if ram < limits.start_ram:
                failures.append(f"available RAM {ram:.1f} < {limits.start_ram} MiB")
            if free is not None and free < limits.start_vram:
                failures.append(
                    f"GPU-wide free VRAM {free:.1f} < {limits.start_vram} MiB"
                )
            if failures:
                raise Pressure("Cold start blocked: " + ", ".join(failures))
        critical = triggers(True)
        danger = bool(critical)
        for key, reason in (triggers(False) | critical).items():
            marker = (key, key in critical)
            if marker not in self.warned:
                print("Warning: " + reason, file=sys.stderr)
                self.warned.add(marker)
        if not danger:
            self.since = None
        elif self.since is None:
            self.since = s["t"]
        elif s["t"] - self.since >= limits.sustained_s:
            raise Pressure(
                f"Pressure for {limits.sustained_s}s: " + ", ".join(critical.values())
            )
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
