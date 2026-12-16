"""Guard a private llama-server process, reuse upstream LlamaCppEngine."""

import asyncio
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from openjarvis.engine.openai_compat_engines import LlamaCppEngine
from openjarvis.monitor_runtime import Session, Settings
from openjarvis.resource_guard import sample


class Standalone(Session):
    def __init__(
        self,
        model,
        binary,
        checkpoint,
        folder,
        layers,
        *,
        settings=Settings(),
        reasoning_budget=None,
        diagnostic=True,
        stop=None,
    ):
        super().__init__(model, settings=settings)
        self.binary = Path(binary).resolve(strict=True)
        self.checkpoint = Path(checkpoint).resolve(strict=True)
        self.folder = folder
        self.layers = layers
        self.budget = reasoning_budget
        self.diagnostic = diagnostic
        self.start_stop = stop
        self.process = None
        self.quant = None
        self.engine = None
        self.key = secrets.token_urlsafe(32)
        self.timing = {}
        self.check_job = None

    def loaded(self):
        return [] if not self.process else [{"context_length": self.settings.context}]

    def __enter__(self):
        if super().loaded():
            raise RuntimeError("Ollama is busy")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.log = (
            (self.folder / "server.log").open("x")
            if self.diagnostic
            else open(os.devnull, "w")
        )
        try:
            start = time.monotonic()
            if self.model == "bolt-e4b":
                asyncio.run(self.pace())
            if self.model.startswith("bolt-"):
                print("Starting guarded Vulkan server…", file=sys.stderr, flush=True)
            asyncio.run(self.guard.run(lambda: self._start(port), cold=True))
            (self.folder / "startup.json").write_text(
                json.dumps(
                    dict(seconds=time.monotonic() - start, samples=self.guard.samples)
                )
            )
            log = (
                Path(self.log.name).read_text(errors="replace")
                if self.diagnostic
                else ""
            )
            match = re.search(r"file type\s*=\s*([^\n]+)", log)
            self.quant = match.group(1).strip() if match else None
            self.engine = LlamaCppEngine(
                host=self.url, api_key=self.key, timeout=self.settings.timeout
            )
            self.engine._client.event_hooks["response"].append(self._timing)
            return self
        except BaseException:
            self.__exit__()
            try:
                (self.folder / "failed-start.json").write_text(
                    json.dumps(self.guard.samples)
                )
            except OSError:
                pass
            raise

    def _timing(self, resp):
        if resp.is_success:
            resp.read()
            self.timing = resp.json().get("timings", {})

    def check_start(self):
        if self.start_stop is not None and self.start_stop.is_set():
            raise InterruptedError("Startup cancelled")

    async def pace(self):
        # Phase 4.1 measured ranges for this specific Q4_K_M layout.
        size = self.checkpoint.stat().st_size
        if size != 6180446624:
            raise ValueError("Unexpected E4B checkpoint size")
        print("Pacing E4B reads before lazy load…", file=sys.stderr, flush=True)
        progress = 0
        async with asyncio.timeout(150):
            with self.checkpoint.open("rb") as src:
                for lo, hi in [(0, 72 * 1024**2), (3065000000, size)]:
                    src.seek(lo)
                    while src.tell() < hi:
                        self.check_start()
                        s = sample()
                        if self.guard.check(s, cold=True) or (s["full"] or 0) >= 2:
                            await asyncio.sleep(0.5)
                            continue
                        if not src.read(min(8 * 1024**2, hi - src.tell())):
                            raise OSError("Short E4B read")
                        if lo and (src.tell() - lo) * 4 // (hi - lo) > progress:
                            progress += 1
                            print(
                                f"E4B paced reads {25 * progress}%",
                                file=sys.stderr,
                                flush=True,
                            )
                        await asyncio.sleep(0.125)
                # Do not stack startup on residual pressure from checkpoint reads.
                while True:
                    self.check_start()
                    s = sample()
                    if not self.guard.check(s, cold=True) and (s["full"] or 0) < 1:
                        break
                    await asyncio.sleep(0.5)

    async def _start(self, port):
        self.check_start()
        cmd = [
            str(self.binary),
            "-m",
            str(self.checkpoint),
            "--alias",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.settings.context),
            "-ngl",
            str(self.layers),
            "-np",
            "1",
            "--no-agent",
            "--no-webui",
            "--no-mmproj",
            "--jinja",
            "--reasoning",
            "on" if self.settings.think else "off",
            *(
                ["--reasoning-budget", str(self.budget)]
                if self.budget is not None
                else []
            ),
            *(["--no-repack", "--no-warmup"] if self.settings.think else []),
            *(
                ["--lazy-mode", "on", "--load-mode", "mmap"]
                if self.model == "bolt-e4b"
                else [
                    "--override-tensor",
                    "^per_layer_token_embd.weight=Vulkan0",
                    "--load-mode",
                    "none",
                ]
            ),
            "--no-host",
            "-b",
            "64" if self.settings.think else "256",
            "-ub",
            "32" if self.settings.think else "128",
            "--cache-ram",
            "0",
            "--fit",
            "off",
            "-lv",
            "4",
        ]
        self.process = subprocess.Popen(
            cmd,
            stdout=self.log,
            stderr=self.log,
            env={"LLAMA_API_KEY": self.key}
            | {
                k: os.environ[k]
                for k in ("HOME", "PATH", "XDG_RUNTIME_DIR", "LANG")
                if k in os.environ
            },
        )
        async with asyncio.timeout(150), httpx.AsyncClient(trust_env=False) as client:
            while self.process.poll() is None:
                self.check_start()
                try:
                    if (await client.get(self.url + "/health")).status_code == 200:
                        return
                except httpx.ConnectError:
                    pass
                await asyncio.sleep(0.25)
        raise RuntimeError("llama-server exited during startup")

    def _stop(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def __exit__(self, *exc):
        self._stop()
        self.log.close()
        if self.engine:
            self.engine.close()
        self.client.close()

    def generate(self, messages, **kwargs):
        if self.process and isinstance(self.process.poll(), int):
            raise RuntimeError("Server stopped. Relaunch Jarvis to resume.")

        async def invoke():
            self.timing = {}
            try:
                async with asyncio.timeout(self.settings.timeout):
                    if self.check_job:
                        self.check_job()
                    pending = asyncio.create_task(
                        asyncio.to_thread(self.engine.generate, messages, **kwargs)
                    )
                    while not pending.done():
                        await asyncio.wait([pending], timeout=0.2)
                        if self.check_job:
                            self.check_job()
                    return pending.result()
            except BaseException:
                self._stop()
                if "pending" in locals():
                    await asyncio.gather(pending, return_exceptions=True)
                raise

        start = time.monotonic()
        result = asyncio.run(self.guard.run(invoke))
        t = self.timing
        self.trace.append(
            dict(
                first_output_s=None,
                elapsed_s=time.monotonic() - start,
                calls=result.get("tool_calls", []),
                content=result["content"],
                load_duration=None,
                eval_count=t.get("predicted_n"),
                eval_duration=t.get("predicted_ms", 0) * 1e6,
                prompt_eval_count=t.get("prompt_n"),
                prompt_eval_duration=t.get("prompt_ms", 0) * 1e6,
                stop=result.get("finish_reason"),
            )
        )
        return result
