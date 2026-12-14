"""HTTP API for the gemini-datagen Live text path (batch-item recipes).

What it serves
--------------
One endpoint, `POST /v1/generate`, wrapping `LiveTextRunner` +
`item_recipe` — the same path the corpus jobs use:

    {"instructions": "...", "items": [{"id": "a1", "text": "..."}], "output_key": "en"}

replies `{"translations": [{"id": ..., "en": "..."}]}` from the Live models and
hands back zipped rows. Any list-in/list-out text task (translation, ASR-output
correction, classification...) is the same call with a different `instructions`.

Why it is shaped this way
-------------------------
* **Queues, then sheds.** Items wait FIFO on the slot semaphore for up to
  `QUEUE_WAIT` seconds (default 30); past that the whole request returns
  `503 Server busy` with a `Retry-After` estimate, so callers back off instead
  of piling onto a saturated pool.
* **Capacity-gated.** The Live API's throughput is sessions × keys (measured:
  ~17 rows/s with 11 keys × 4 workers on `gemini-3.1-flash-live-preview`). The
  server holds one opener semaphore of exactly `len(keys) × workers_per_key`
  slots — the measured ceiling — so load sheds with `429 + Retry-After`
  instead of collapsing the key pool, and `/v1/capacity` reports live
  throughput, so callers (and you) can size usage against real capacity.
* **One pooled runner.** Sessions are pooled per key and recycled
  (`LiveTextConfig.session_pool`), so requests of any size reuse websockets
  instead of paying a connect per item.
* **Bearer auth for public exposure.** Put `SERVICE_API_KEYS=<token>,...` in
  the `.env` (see below) and every request must send
  `Authorization: Bearer <token>`; without it the API returns 401.
  Generate one with `python -c "import secrets; print('gd_'+secrets.token_urlsafe(32))"`.

Config file (`.env`, or `DATAGEN_ENV=/path/to/.env`):
    GEMINI_KEYS=k1,k2,...
    SERVICE_API_KEYS=gd_...          # omit to run open (local dev)

Run
---
Local:      `uvicorn gemini_datagen.server:app --port 8000`
Modal:      `modal deploy src/gemini_datagen/modal_app.py`  (see that file)

Config (env):
    GEMINI_KEYS       comma-separated Live API keys (required)
    MODEL             default models/gemini-3.1-flash-live-preview
    WORKERS_PER_KEY   default 4 (the measured sweet spot)
    SERVICE_API_KEYS  optional bearer tokens; empty = open
    SYSTEM_PROMPT     the model's role for this deployment. REQUIRED unless the
                      caller sends `instructions` per request; with neither set
                      the service refuses to start (no silent default role).
    REQUEST_TIMEOUT   default 300s per item
    MAX_ITEMS         default 200 items per request

Requests carry `instructions` (the task in plain words, e.g. "translate Twi to
English"). `SYSTEM_PROMPT` in the .env is the deployment-level default when a
request omits it.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from .live_text import (LiveTextConfig, LiveTextRunner, item_recipe,
                        parse_json_response)

CAPACITY_MARGIN = 0.8   # serve at 80% of the measured session ceiling
DEFAULT_QUEUE_WAIT = 30.0  # seconds a request may wait for a slot before 503


class ServerBusy(Exception):
    """Raised when no slot freed within `queue_wait`; carries the retry estimate."""

    def __init__(self, retry_after: float, slots: int, wait: float):
        self.retry_after = max(1.0, round(retry_after))
        super().__init__(f"server busy: all {slots} slots occupied for >{wait:.0f}s")


def _env_list(name: str) -> List[str]:
    return [v.strip() for v in os.environ.get(name, "").split(",") if v.strip()]


class Capacity:
    """Rolling throughput measurement that drives the shed threshold."""

    def __init__(self) -> None:
        self._events: List[float] = []
        self._lock = threading.Lock()

    def tick(self, n: int = 1) -> None:
        now = time.monotonic()
        with self._lock:
            self._events.extend([now] * n)
            cutoff = now - 60.0
            self._events = [t for t in self._events if t >= cutoff]

    def rows_per_second(self) -> float:
        now = time.monotonic()
        with self._lock:
            return len(self._events) / 60.0 if self._events and now - self._events[0] > 30 else 0.0

    def depth(self) -> int:
        return len(self._events)


class TextGenService:
    """One pooled LiveTextRunner shared by every request.

    Config comes from the environment plus an optional `.env` file: set
    `DATAGEN_ENV` to its path (default `.env` in the working directory).
    Existing environment variables always win over the file.
    """

    def __init__(self) -> None:
        from .env import load as _load_env

        _load_env(os.environ.get("DATAGEN_ENV") or None)
        self.keys = _env_list("GEMINI_KEYS")
        if not self.keys:
            raise RuntimeError("GEMINI_KEYS is required (comma-separated Live API keys)")
        self.model = os.environ.get("MODEL", "models/gemini-3.1-flash-live-preview")
        self.workers_per_key = int(os.environ.get("WORKERS_PER_KEY", "4"))
        self.request_timeout = float(os.environ.get("REQUEST_TIMEOUT", "300"))
        self.queue_wait = float(os.environ.get("QUEUE_WAIT", str(DEFAULT_QUEUE_WAIT)))
        self.max_items = int(os.environ.get("MAX_ITEMS", "200"))
        self.waiting = 0
        self.system_prompt = os.environ.get("SYSTEM_PROMPT", "").strip()
        self.tokens = _env_list("SERVICE_API_KEYS")

        self.runner = LiveTextRunner(LiveTextConfig(
            api_keys=self.keys,
            model=self.model,
            workers_per_key=self.workers_per_key,
            max_retries=4,
            request_timeout=self.request_timeout,
        ))
        # The measured ceiling: one turn per session slot. Serving at
        # CAPACITY_MARGIN keeps headroom for retries and connects.
        self.slots = max(1, int(len(self.keys) * self.workers_per_key * CAPACITY_MARGIN))
        self.gate = asyncio.Semaphore(self.slots)
        self.capacity = Capacity()
        self._rr = 0

    def _instructions(self, instructions: str) -> str:
        """The role/task for a request: per-call `instructions` win, else the
        deployment-level SYSTEM_PROMPT; with neither, no request may run."""
        text = (instructions or "").strip() or self.system_prompt
        if not text:
            raise ValueError(
                "no instructions: send them with the request or set SYSTEM_PROMPT "
                "in the deployment .env")
        return text

    async def generate(self, instructions: str, items: List[dict],
                       output_key: str = "en",
                       batch_size: int = 1) -> Dict[str, Any]:
        instructions = self._instructions(instructions)
        if not items:
            return {"results": [], "failed": [], "rows_per_second": 0.0}
        if len(items) > self.max_items:
            raise ValueError(f"{len(items)} items exceeds MAX_ITEMS={self.max_items}")

        recipe = item_recipe(name="api_generate", instructions=instructions,
                             batch_size=max(1, int(batch_size)), output_key=output_key)
        sem = self.gate
        rb = self.capacity.rows_per_second()

        async def one(it: dict) -> dict:
            prompt = recipe.prompt_builder([{"id": 0, "text": it["text"]}])
            idx = self._rr % len(self.keys)
            self._rr += 1
            raw = await self.runner.generate_text(prompt, recipe, idx)
            rows = recipe.row_mapper(parse_json_response(raw), [{"id": it["id"],
                                                                 "text": it["text"]}])
            return rows[0]

        # Queueing: items wait FIFO on the slot semaphore for up to `queue_wait`
        # seconds (one shared deadline, so a burst fails together, not one by
        # one). Past the deadline the whole request gets ServerBusy and the
        # still-waiting tasks are cancelled; slots are always released.
        deadline = time.monotonic() + self.queue_wait

        def retry_after() -> float:
            rps = max(self.capacity.rows_per_second(), 0.1)
            return max(2.0, self.waiting / rps)

        async def guarded(it: dict) -> dict:
            self.waiting += 1
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ServerBusy(retry_after(), self.slots, self.queue_wait)
                try:
                    await asyncio.wait_for(sem.acquire(), timeout=remaining)
                except asyncio.TimeoutError:
                    raise ServerBusy(retry_after(), self.slots, self.queue_wait) from None
            finally:
                self.waiting -= 1
            try:
                row = await asyncio.wait_for(one(it), self.request_timeout)
                self.capacity.tick(1)
                return {"ok": True, "row": row}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "id": it.get("id"), "error": f"{type(exc).__name__}: {exc}"}
            finally:
                sem.release()

        started = time.perf_counter()
        tasks = [asyncio.create_task(guarded(it)) for it in items]
        try:
            out = await asyncio.gather(*tasks)
        except ServerBusy:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        results = [r["row"] for r in out if r["ok"] and "row" in r]
        failed = [{"id": r["id"], "error": r["error"]} for r in out if not r["ok"]]
        wall = max(time.perf_counter() - started, 1e-9)
        return {
            "results": results,
            "failed": failed,
            "rows_per_second": round(len(results) / wall, 3),
            "capacity_rows_per_second": round(rb, 3),
            "slots": self.slots,
        }

    async def audio_turn(self, wav16: "np.ndarray", instructions: str) -> str:
        """One user utterance (16 kHz float32 mono) -> the assistant's English reply.

        Opens a Live session carrying the deployment role, streams the audio as
        realtime input, and harvests the model's own output transcript — the
        frontend shows text only. Shares the request gate with /v1/generate so
        audio turns respect the same capacity.
        """
        from google.genai import types

        role = self._instructions(instructions)
        async with self.gate:
            client = self.runner.clients[self._rr % len(self.runner.clients)]
            self._rr += 1
            cfg = types.LiveConnectConfig(
                response_modalities=[types.Modality.AUDIO],
                system_instruction=types.Content(parts=[types.Part(text=role)]),
                output_audio_transcription=types.AudioTranscriptionConfig(),
            )
            async with client.aio.live.connect(model=self.model, config=cfg) as session:
                pcm = (np.clip(wav16, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
                chunk = 16000 * 2 // 10  # 100 ms
                for i in range(0, len(pcm), chunk):
                    await session.send_realtime_input(audio=types.Blob(
                        data=pcm[i:i + chunk], mime_type="audio/pcm;rate=16000"))
                    await asyncio.sleep(0.01)
                await session.send_realtime_input(audio_stream_end=True)
                parts: List[str] = []
                async for msg in session.receive():
                    sc = msg.server_content
                    if sc is not None:
                        if sc.output_transcription is not None and sc.output_transcription.text:
                            parts.append(sc.output_transcription.text)
                        if sc.turn_complete:
                            break
                return "".join(parts).strip()

    def stats(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "keys": len(self.keys),
            "workers_per_key": self.workers_per_key,
            "slots": self.slots,
            "role_configured": bool(self.system_prompt),
            "queue_wait_seconds": self.queue_wait,
            "waiting": self.waiting,
            "auth_required": bool(self.tokens),
            "measured_rows_per_second": round(self.capacity.rows_per_second(), 3),
            "last_minute_rows": self.capacity.depth(),
        }


_service: Optional[TextGenService] = None


def get_service() -> TextGenService:
    global _service
    if _service is None:
        _service = TextGenService()
    return _service


try:                            # module scope: FastAPI resolves type hints through
    from pydantic import BaseModel, Field   # module globals, not function locals

    class GenerateRequest(BaseModel):
        instructions: str = Field("", description="the task; empty = the deployment SYSTEM_PROMPT")
        items: List[Dict[str, str]] = Field(..., description='[{"id","text"} pairs]')
        output_key: str = "en"
        batch_size: int = 1
except ImportError:             # core-lib use without the server extra
    GenerateRequest = None      # type: ignore[assignment, misc]


def create_app():
    from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

    app = FastAPI(title="gemini-datagen text API", version="1.0")
    bearer = HTTPBearer(auto_error=False)
    # postponed annotations make pydantic resolve route types via module globals;
    # publish the function-local fastapi names so `audio: UploadFile` resolves
    import sys
    _mod = sys.modules[__name__]
    _mod.UploadFile = UploadFile
    _mod.File = File

    def _auth(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> None:
        service = get_service()
        if service.tokens and (creds is None or creds.credentials not in service.tokens):
            raise HTTPException(status_code=401, detail="invalid or missing bearer token")

    @app.get("/health")
    async def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/capacity")
    async def capacity(_: None = Depends(_auth)) -> Dict[str, Any]:
        return get_service().stats()

    @app.post("/v1/wake")
    async def wake() -> Dict[str, Any]:
        """Boot signal for scale-to-zero deployments: the client fires this when
        the user starts recording, so the container (and the session runner) are
        warm by the time the audio arrives. Open — it only warms, serves no data."""
        service = get_service()
        return {"status": "waking", "slots": service.slots,
                "role_configured": bool(service.system_prompt)}

    @app.post("/v1/audio", dependencies=[Depends(_auth)])
    async def audio(audio: UploadFile = File(...), instructions: str = "") -> Dict[str, Any]:
        """Mic audio in (any format ffmpeg reads), assistant English text out."""
        import shutil
        import subprocess
        import tempfile

        service = get_service()
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "input"
            with open(src, "wb") as fh:
                shutil.copyfileobj(audio.file, fh)
            dst = Path(td) / "16k.wav"
            proc = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", "-f", "wav", str(dst),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            _, err = await proc.communicate()
            if proc.returncode != 0:
                raise HTTPException(status_code=400,
                                    detail=f"could not decode audio: {err.decode()[-160:]}")
            import soundfile as sf

            wav, _ = sf.read(dst, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(1)
            if wav.size < 1600:  # <0.1 s
                raise HTTPException(status_code=400, detail="audio too short")
            try:
                text = await asyncio.wait_for(
                    service.audio_turn(wav, instructions), service.request_timeout)
            except ServerBusy as exc:
                raise HTTPException(status_code=503, detail=str(exc),
                                    headers={"Retry-After": str(exc.retry_after)}) from exc
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return {"text": text}

    @app.post("/v1/generate", dependencies=[Depends(_auth)])
    async def generate(req: GenerateRequest) -> Dict[str, Any]:
        service = get_service()
        try:
            return await service.generate(req.instructions, req.items,
                                          req.output_key, req.batch_size)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ServerBusy as exc:
            raise HTTPException(status_code=503, detail=str(exc),
                                headers={"Retry-After": str(exc.retry_after)}) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app


try:
    app = create_app()      # uvicorn target: gemini_datagen.server:app
except ImportError:         # fastapi not installed (core lib use); server extra adds it
    app = None

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))