"""On-demand Linux snapshots. None denotes unavailable data, [] no visible entries."""

from __future__ import annotations

import os
import platform
import re
import time
from pathlib import Path

import psutil

DRM = Path("/sys/class/drm")
HWMON = Path("/sys/class/hwmon")
AMD_IDS = Path("/usr/share/libdrm/amdgpu.ids")
SAMPLE_SECONDS = 0.1
UNAVAILABLE = (OSError, psutil.Error, ValueError, NotImplementedError)


def _read(path):
    try:
        return path.read_text().strip() or None
    except (OSError, UnicodeError):
        return None


def _number(path):
    try:
        return int(_read(path) or "")
    except ValueError:
        return None


def _temperature(directory):
    """Maximum reported sensor temperature in Celsius."""
    values = [_number(p) for p in directory.glob("temp*_input")]
    return max((v / 1000 for v in values if v is not None), default=None)


def _gpu_name(device, revision):
    ids = _read(AMD_IDS)
    if ids and device and revision:
        for line in ids.splitlines():
            parts = [s.strip() for s in line.lower().split(",", 2)]
            if len(parts) == 3 and parts[:2] == [
                device.removeprefix("0x"),
                revision.removeprefix("0x"),
            ]:
                return line.split(",", 2)[2].strip()
    return None


def gpu():
    """Discover AMD DRM cards, excluding connector entries."""
    cards = []
    for card in sorted(DRM.iterdir()):
        if not re.fullmatch(r"card[0-9]+", card.name):
            continue
        dev = card / "device"
        if _read(dev / "vendor") != "0x1002":
            continue
        device = _read(dev / "device")
        cards.append(
            dict(
                card=card.name,
                pci_device=device,
                model=_read(dev / "product_name")
                or _gpu_name(device, _read(dev / "revision")),
                busy_percent=_number(dev / "gpu_busy_percent"),
                vram_total_bytes=_number(dev / "mem_info_vram_total"),
                vram_used_bytes=_number(dev / "mem_info_vram_used"),
                temperature_c=max(
                    (
                        t
                        for h in (dev / "hwmon").glob("hwmon*")
                        if (t := _temperature(h)) is not None
                    ),
                    default=None,
                ),
            )
        )
    return cards


def _cpu_temperature():
    cpu_values = [
        _temperature(h)
        for h in HWMON.glob("hwmon*")
        if _read(h / "name") in {"k10temp", "coretemp", "zenpower"}
    ]
    return max((t for t in cpu_values if t is not None), default=None)


def cpu():
    try:
        freq = psutil.cpu_freq()
    except UNAVAILABLE:
        freq = None
    return dict(
        utilization_percent=psutil.cpu_percent(interval=SAMPLE_SECONDS),
        frequency_mhz=freq.current if freq else None,
        physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(),
    )


def memory():
    ram = psutil.virtual_memory()
    swap = psutil.swap_memory()
    return dict(
        ram=dict(
            total_bytes=ram.total,
            available_bytes=ram.available,
            used_bytes=ram.used,
            used_percent=ram.percent,
        ),
        swap=dict(
            total_bytes=swap.total,
            used_bytes=swap.used,
            free_bytes=swap.free,
            used_percent=swap.percent,
        ),
    )


def disk():
    usage = psutil.disk_usage("/")
    return dict(
        mount="/",
        total_bytes=usage.total,
        available_bytes=usage.free,
        used_bytes=usage.used,
        used_percent=usage.percent,
    )


def _tasks():
    """Read Linux proc stat fields 14, 15, 22 and 24. Match PID and start tick."""
    for pid in psutil.pids():
        raw = _read(Path("/proc") / str(pid) / "stat")
        if not raw:
            continue
        # comm can contain spaces and parentheses. Never access argv or environ.
        prefix, _, tail = raw.rpartition(")")
        fields = tail.split()
        try:
            key = (pid, int(fields[19]))
            ticks = int(fields[11]) + int(fields[12])
            pages = int(fields[21])
        except (ValueError, IndexError):
            continue
        if pid != os.getpid():
            yield key, (prefix.partition("(")[2], ticks, pages)


def processes():
    """Top five peers. Exclude the sampler. 100% equals one logical CPU."""
    pagesize = os.sysconf("SC_PAGE_SIZE")
    hz = os.sysconf("SC_CLK_TCK")
    start = time.monotonic()
    before = dict(_tasks())
    time.sleep(SAMPLE_SECONDS)
    elapsed = time.monotonic() - start
    rows = []
    for key, (name, ticks, pages) in _tasks():
        if key in before:
            percent = 100 * (ticks - before[key][1]) / (elapsed * hz)
            rows.append(
                dict(
                    name=name, cpu_percent=round(percent, 1), rss_bytes=pages * pagesize
                )
            )
    return dict(
        top_cpu=sorted(rows, key=lambda r: r["cpu_percent"], reverse=True)[:5],
        top_ram=sorted(rows, key=lambda r: r["rss_bytes"], reverse=True)[:5],
    )


def system():
    info = _read(Path("/proc/cpuinfo")) or ""
    model = next(
        (
            line.partition(":")[2].strip()
            for line in info.splitlines()
            if line.startswith("model name")
        ),
        None,
    )
    try:
        distro = platform.freedesktop_os_release().get("PRETTY_NAME")
    except (OSError, UnicodeError):
        distro = None
    return dict(
        os=distro or platform.system(),
        kernel=platform.release(),
        architecture=platform.machine(),
        cpu_model=model,
    )


def network():
    return {
        name: {"up": stats.isup, "speed_mbps": stats.speed or None}
        for name, stats in psutil.net_if_stats().items()
    }


def uptime():
    return {"seconds": round(time.clock_gettime(time.CLOCK_BOOTTIME), 2)}


_SECTIONS = {
    f.__name__: f for f in (cpu, memory, gpu, disk, processes, uptime, system, network)
}
ACTIONS = (*_SECTIONS, "temperatures", "overview")


def _optional(reader):
    try:
        return reader()
    except UNAVAILABLE:
        return None


def collect(action: str = "overview") -> dict:
    """Collect only requested sections. Unreadable metrics become JSON null."""
    if action not in ACTIONS:
        raise ValueError("Unknown monitor action")
    result = {
        key: _optional(reader)
        for key, reader in _SECTIONS.items()
        if action in (key, "overview")
    }
    if action in ("temperatures", "overview"):
        cards = result["gpu"] if "gpu" in result else _optional(gpu)
        result["temperatures"] = {
            "cpu_c": _optional(_cpu_temperature),
            "gpu_c": {c["card"]: c["temperature_c"] for c in cards}
            if cards is not None
            else None,
        }
    return result
