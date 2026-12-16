"""Cancellable local Ollama adapter for the read-only example and benchmarks."""

import asyncio
import json
import time
from dataclasses import dataclass

import httpx

from openjarvis.engine._base import messages_to_dicts
from openjarvis.resource_guard import Guard, Limits, Pressure

HOST = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class Settings:
    context: int = 4096
    temperature: float = 0
    turns: int = 3
    max_tokens: int = 512
    timeout: float = 120
    think: bool | None = False

    def __post_init__(self):
        if min(self.context, self.turns, self.max_tokens, self.timeout) <= 0:
            raise ValueError(
                "Context, turns, token budget and timeout must be positive"
            )


class Session:
    """Use an initially idle local server. Never evict a pre-existing model."""

    def __init__(self, model, settings=Settings(), limits=Limits()):
        self.model = model
        self.settings = settings
        self.limits = limits
        self.client = httpx.Client(base_url=HOST, trust_env=False, timeout=10)
        self.owned = False
        self.reset()

    def reset(self):
        self.guard = Guard(self.limits)
        self.trace = []

    def loaded(self):
        return self.client.get("/api/ps").raise_for_status().json()["models"]

    def __enter__(self):
        try:
            return self._prepare()
        except BaseException:
            self.client.close()
            raise

    def _prepare(self):
        tags = self.client.get("/api/tags").raise_for_status().json()["models"]
        tag = next((x for x in tags if x["name"] == self.model), None)
        if not tag:
            raise ValueError("Choose an already installed model tag")
        self.quant = tag["details"].get("quantization_level")
        if self.loaded():
            raise Pressure(
                "Ollama is already in use. Leave existing sessions untouched."
            )
        return self

    def __exit__(self, *exc):
        try:
            if self.owned:
                models = self.loaded()
                if len(models) == 1 and models[0]["name"] == self.model:
                    self.client.post(
                        "/api/generate", json={"model": self.model, "keep_alive": 0}
                    ).raise_for_status()
        finally:
            self.client.close()

    def generate(self, messages, *, model, temperature, max_tokens, **kwargs):
        if model != self.model:
            raise ValueError("Unexpected model")
        loaded = self.loaded()
        if loaded and (not self.owned or any(x["name"] != model for x in loaded)):
            raise Pressure("Unexpected Ollama session")
        body = messages_to_dicts(messages)
        for msg in body:
            for tc in msg.get("tool_calls", []):
                fn = tc["function"]
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
        payload = dict(
            model=model,
            messages=body,
            tools=kwargs.get("tools", []),
            stream=True,
            options=dict(
                num_ctx=self.settings.context,
                temperature=temperature,
                num_predict=max_tokens,
            ),
        )
        if self.settings.think is not None:
            payload["think"] = self.settings.think
        return asyncio.run(
            self.guard.run(lambda: self._stream(payload), cold=not loaded)
        )

    async def _stream(self, payload):
        calls = []
        parts = []
        start = time.monotonic()
        trace = {"first_output_s": None, "calls": calls}
        self.trace.append(trace)
        async with (
            asyncio.timeout(self.settings.timeout),
            httpx.AsyncClient(
                base_url=HOST, trust_env=False, timeout=self.settings.timeout
            ) as client,
        ):
            self.owned = True
            async with client.stream("POST", "/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if chunk.get("error"):
                        raise RuntimeError("Ollama stream failed")
                    msg = chunk.get("message", {})
                    if msg.get("content"):
                        parts.append(msg["content"])
                    for tc in msg.get("tool_calls", []):
                        fn = tc["function"]
                        args = fn["arguments"]
                        calls.append(
                            dict(
                                id=tc.get("id", f"call_{len(calls)}"),
                                name=fn["name"],
                                arguments=args
                                if isinstance(args, str)
                                else json.dumps(args),
                            )
                        )
                    if (parts or calls) and trace["first_output_s"] is None:
                        trace["first_output_s"] = time.monotonic() - start
                    if chunk.get("done"):
                        for key in (
                            "load_duration",
                            "prompt_eval_count",
                            "prompt_eval_duration",
                            "eval_count",
                            "eval_duration",
                        ):
                            trace[key] = chunk.get(key)
                        trace["content"] = "".join(parts)
                        trace["elapsed_s"] = time.monotonic() - start
                        trace["stop"] = chunk.get("done_reason")
                        return dict(
                            content=trace["content"],
                            tool_calls=calls,
                            usage=dict(
                                completion_tokens=chunk.get("eval_count", 0),
                                prompt_tokens=chunk.get("prompt_eval_count", 0),
                            ),
                        )
        raise RuntimeError("Incomplete Ollama stream")
