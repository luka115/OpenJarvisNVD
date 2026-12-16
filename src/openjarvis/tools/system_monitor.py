from __future__ import annotations

import json
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.host_metrics import ACTIONS, collect
from openjarvis.tools._stubs import BaseTool, ToolSpec


@ToolRegistry.register("system_monitor")
class SystemMonitorTool(BaseTool):
    tool_id = "system_monitor"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="system_monitor",
            description="Retrieve read-only information about the host system.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": (
                            "Linux snapshot. Null means unavailable. "
                            "Root disk. CPU per core, host process excluded."
                        ),
                        "enum": list(ACTIONS),
                    }
                },
                "required": ["action"],
                "additionalProperties": False,
            },
            category="system",
            required_capabilities=["file:read"],
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "")

        if action not in ACTIONS or set(params) != {"action"}:
            return ToolResult(
                self.tool_id, '{"error":"Invalid monitor request"}', success=False
            )
        data = collect(action)
        return ToolResult(
            self.tool_id,
            json.dumps(data, allow_nan=False),
            success=any(value is not None for value in data.values()),
        )
