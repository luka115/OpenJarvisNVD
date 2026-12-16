"""Linux collector and OpenJarvis integration tests."""

import json
from types import SimpleNamespace

import pytest

from openjarvis import host_metrics as m
from openjarvis.tools.system_monitor import SystemMonitorTool


def test_dynamic_gpu_and_sensors(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "DRM", tmp_path)
    monkeypatch.setattr(m, "HWMON", tmp_path)
    monkeypatch.setattr(m, "AMD_IDS", tmp_path / "ids")
    assert m.gpu() == []
    assert m.collect("temperatures")["temperatures"] == {"cpu_c": None, "gpu_c": {}}
    (tmp_path / "ids").write_text("67DF, EF, Radeon test")
    for card, vendor in [
        ("card17", "0x1002"),
        ("card17-DP-1", "0x1002"),
        ("card0", "0x8086"),
    ]:
        dev = tmp_path / card / "device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor)
    dev = tmp_path / "card17/device"
    for key, value in dict(
        device="0x67df",
        revision="0xef",
        gpu_busy_percent="34",
        mem_info_vram_total="4096",
        mem_info_vram_used="bad",
    ).items():
        (dev / key).write_text(value)
    for folder, name, temp in [
        (dev / "hwmon/hwmon7", "amdgpu", "53000"),
        (tmp_path / "hwmon2", "k10temp", "42125"),
    ]:
        folder.mkdir(parents=True)
        (folder / "name").write_text(name)
        (folder / "temp1_input").write_text(temp)
    (card,) = m.gpu()
    assert card["model"] == "Radeon test"
    assert card["busy_percent"] == 34
    assert card["vram_total_bytes"] == 4096 and card["vram_used_bytes"] is None
    assert m.collect("temperatures")["temperatures"] == {
        "cpu_c": 42.125,
        "gpu_c": {"card17": 53},
    }


def denied(*args):
    raise PermissionError("private")


def test_permission_and_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(m, "DRM", tmp_path / "missing")
    monkeypatch.setattr(m.psutil, "disk_usage", denied)
    monkeypatch.setattr(m.psutil, "cpu_freq", denied)
    monkeypatch.setattr(m, "SAMPLE_SECONDS", 0.001)
    result = SystemMonitorTool().execute(action="overview")
    data = json.loads(result.content)
    assert result.success and "private" not in result.content
    assert data["gpu"] is data["disk"] is data["cpu"]["frequency_mhz"] is None
    assert data["memory"]["ram"]["total_bytes"] > 0
    assert not SystemMonitorTool().execute(action="disk").success


def test_processes(monkeypatch):
    monkeypatch.setattr(m.psutil, "pids", lambda: [10, 11, 12, 13])
    monkeypatch.setattr(m.os, "getpid", lambda: 13)
    monkeypatch.setattr(m.os, "sysconf", lambda k: 100 if k == "SC_CLK_TCK" else 4096)
    monkeypatch.setattr(m.time, "sleep", lambda _: None)
    times = iter([3, 4])
    monkeypatch.setattr(m.time, "monotonic", lambda: next(times))
    calls = iter([0, 0, 0, 0, 1, 1, 1, 1])

    def stat(path):
        assert path.name == "stat"
        pid = int(path.parent.name)
        phase = next(calls)
        fields = ["0"] * 22
        fields[11] = str(phase * (20 - pid))
        fields[19] = str(phase if pid == 12 else 0)
        fields[21] = str(pid)
        return f"{pid} (job ) {pid}) " + " ".join(fields)

    monkeypatch.setattr(m, "_read", stat)
    rows = m.processes()
    assert len(rows["top_ram"]) == 2
    assert rows["top_cpu"][0] == dict(name="job ) 10", cpu_percent=10, rss_bytes=40960)
    assert rows["top_ram"][0]["rss_bytes"] == 45056


def test_network(monkeypatch):
    monkeypatch.setattr(
        m.psutil, "net_if_stats", lambda: {"test": SimpleNamespace(isup=False, speed=0)}
    )
    assert m.network() == {"test": {"up": False, "speed_mbps": None}}


@pytest.mark.parametrize(
    "params",
    [{}, {"action": "shell"}, {"action": "disk", "path": "private"}, {"action": []}],
)
def test_invalid(params):
    result = SystemMonitorTool().execute(**params)
    assert not result.success and "private" not in result.content


def test_linux_overview():
    result = SystemMonitorTool().execute(action="overview")
    data = json.loads(result.content)
    assert result.success and set(data) == set(m.ACTIONS) - {"overview"}
    assert 0 <= data["cpu"]["utilization_percent"] <= 100
    assert data["cpu"]["logical_cores"] >= 1
    assert data["uptime"]["seconds"] > 0
    assert data["system"]["kernel"] and data["system"]["os"]
    assert data["disk"]["total_bytes"] >= data["disk"]["available_bytes"]
    for key in ("ram", "swap"):
        assert 0 <= data["memory"][key]["used_percent"] <= 100


def test_discovery():
    # The shared fixture clears registries. Check a clean interpreter's imports.
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import openjarvis.tools
from openjarvis.core.registry import ToolRegistry
from openjarvis.mcp.server import MCPServer
from openjarvis.mcp.protocol import MCPRequest
tool=ToolRegistry.create("system_monitor")
assert tool.execute(action="uptime").success
response=MCPServer().handle(MCPRequest(method="tools/list",id=1))
assert [t["name"] for t in response.result["tools"]].count("system_monitor")==1
""",
        ],
        check=True,
    )


def test_cpu_frequency_and_counts(monkeypatch):
    monkeypatch.setattr(
        m.psutil, "cpu_count", lambda logical=True: 12 if logical else 6
    )
    monkeypatch.setattr(m.psutil, "cpu_percent", lambda interval: 17)
    monkeypatch.setattr(m.psutil, "cpu_freq", lambda: SimpleNamespace(current=3300))
    assert m.collect("cpu") == {
        "cpu": dict(
            frequency_mhz=3300,
            logical_cores=12,
            physical_cores=6,
            utilization_percent=17,
        )
    }


def test_denied_sensor_and_unreadable_process(monkeypatch):
    monkeypatch.setattr(m.Path, "read_text", denied)
    assert m._number(m.AMD_IDS) is None
    monkeypatch.setattr(m.psutil, "pids", lambda: [100])
    assert list(m._tasks()) == []


@pytest.mark.parametrize("action", m.ACTIONS[:-1])
def test_individual_result(action):
    result = SystemMonitorTool().execute(action=action)
    assert result.tool_name == "system_monitor"
    assert list(json.loads(result.content)) == [action]
