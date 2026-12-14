"""Gemini Live quota metadata, request validation, and async per-minute limiting.

The Live API has separate per-minute quotas from the TTS API, and the limits are
model-specific. A run that only counts requests can still exceed a token quota;
a transcription run that only counts requests can exceed the audio-token quota.
This module centralises the model catalogue and rolling-window enforcement used
by every Live API path in the package.
"""
from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

WINDOW_SECONDS = 60.0
DEFAULT_SAFETY = 0.9
DEFAULT_COOLDOWN = 60.0
TEXT_CHARS_PER_TOKEN = 4.0
DEFAULT_AUDIO_TOKENS_PER_SECOND = 25.0
DEFAULT_WORDS_PER_SECOND = 2.5

QUOTA_ERROR_MARKERS = (
    "429",
    "quota",
    "rate limit",
    "rate_limit",
    "resource_exhausted",
    "1011",
)


class LiveQuotaError(RuntimeError):
    """Raised when a Live request cannot fit inside the model's quota."""


@dataclass(frozen=True)
class LiveQuota:
    """Per-minute limits for one Live model. None means unlimited."""

    model: str
    label: str
    requests_per_minute: Optional[int] = None
    tokens_per_minute: Optional[int] = None
    audio_tokens_per_minute: Optional[int] = None


CATALOG: Dict[str, LiveQuota] = {
    q.model: q
    for q in [
        LiveQuota(
            "gemini-2.5-flash-native-audio-latest",
            "Gemini 2.5 Flash Native Audio",
            tokens_per_minute=1_000_000,
        ),
        LiveQuota(
            "gemini-3.1-flash-live-preview",
            "Gemini 3 Flash Live",
            tokens_per_minute=65_000,
        ),
        LiveQuota(
            "gemini-3.5-live-translate-preview",
            "Gemini 3.5 Live Translate",
            requests_per_minute=20_000,
        ),
        LiveQuota(
            "gemini-3.5-transcribe-live",
            "Gemini 3.5 Transcribe Live",
            tokens_per_minute=20_000,
        ),
        LiveQuota(
            "gemini-3.8-live",
            "Gemini 3.8 Live",
            tokens_per_minute=65_000,
        ),
    ]
}

ALIASES: Dict[str, str] = {
    "gemini-3-flash-live": "gemini-3.1-flash-live-preview",
    "gemini-3.1-flash-live": "gemini-3.1-flash-live-preview",
    "gemini-3.5-live": "gemini-3.5-live-translate-preview",
    "gemini-3.5-live-translate": "gemini-3.5-live-translate-preview",
    "gemini-3.8-live-extended-thinking": "gemini-3.8-live",
}


def canonical_model(model: str) -> str:
    """Normalise a Live model name for catalogue lookup."""
    key = (model or "").strip().lower()
    if key.startswith("models/"):
        key = key[len("models/"):]
    return ALIASES.get(key, key)


def quota_for(model: str, strict: bool = False) -> Optional[LiveQuota]:
    """Return the quota entry for a model, or None when it is not catalogued."""
    quota = CATALOG.get(canonical_model(model))
    if quota is None and strict:
        raise LiveQuotaError(
            f"No per-minute quota metadata for {model!r}. Add it to "
            "gemini_datagen.live_limits.CATALOG or disable live_quota_strict."
        )
    return quota


def effective_limit(limit: Optional[int], safety: float = DEFAULT_SAFETY) -> Optional[int]:
    """Apply a safety margin to a per-minute limit."""
    if limit is None:
        return None
    margin = min(1.0, max(0.01, float(safety)))
    return max(1, int(limit * margin))


def validate_live_request(
    model: str,
    requests: int = 1,
    tokens: int = 0,
    audio_tokens: int = 0,
    safety: float = DEFAULT_SAFETY,
    strict: bool = False,
) -> Optional[LiveQuota]:
    """Validate one estimated Live request against the model's per-minute quota."""
    quota = quota_for(model, strict=strict)
    if quota is None:
        return None
    amounts = {
        "requests": max(0, int(requests)),
        "tokens": max(0, int(tokens)),
        "audio_tokens": max(0, int(audio_tokens)),
    }
    for dimension, amount in amounts.items():
        limit = effective_limit(getattr(quota, f"{dimension}_per_minute"), safety)
        if limit is not None and amount > limit:
            raise LiveQuotaError(
                f"One Live request for {quota.label} needs {amount} {dimension}, "
                f"above the effective per-minute limit of {limit}."
            )
    return quota


def estimate_text_tokens(text: Optional[str]) -> int:
    """Estimate text tokens from character count."""
    return max(1, math.ceil(len(text or "") / TEXT_CHARS_PER_TOKEN))


def estimate_audio_tokens(
    pcm_bytes: int,
    sample_rate: int = 24000,
    audio_tokens_per_second: float = DEFAULT_AUDIO_TOKENS_PER_SECOND,
) -> int:
    """Estimate audio tokens from 16-bit mono PCM length."""
    seconds = max(0.0, float(pcm_bytes)) / (max(1, int(sample_rate)) * 2.0)
    return max(1, math.ceil(seconds * max(0.1, audio_tokens_per_second)))


def estimate_output_audio_tokens(
    text: Optional[str],
    audio_tokens_per_second: float = DEFAULT_AUDIO_TOKENS_PER_SECOND,
    words_per_second: float = DEFAULT_WORDS_PER_SECOND,
) -> int:
    """Estimate spoken output tokens for a TTS/Live text turn."""
    words = max(1, len((text or "").split()))
    seconds = max(0.5, words / max(0.1, words_per_second))
    return max(1, math.ceil(seconds * max(0.1, audio_tokens_per_second)))


class LiveQuotaLimiter:
    """Rolling-minute limiter for Live request, token, and audio-token quotas."""

    def __init__(
        self,
        quota: Optional[LiveQuota] = None,
        *,
        safety: float = DEFAULT_SAFETY,
        cooldown: float = DEFAULT_COOLDOWN,
        window: float = WINDOW_SECONDS,
        clock=None,
        sleep=None,
    ):
        self.quota = quota
        self.safety = safety
        self.cooldown = max(0.0, float(cooldown))
        self.window = max(0.01, float(window))
        self._clock = clock or time.monotonic
        self._sleep = sleep or asyncio.sleep
        self._lock = asyncio.Lock()
        self._cooldown_until = 0.0
        self._events: Dict[str, List[tuple]] = {
            "requests": [],
            "tokens": [],
            "audio_tokens": [],
        }

    def _limit(self, dimension: str) -> Optional[int]:
        if self.quota is None:
            return None
        return effective_limit(getattr(self.quota, f"{dimension}_per_minute"), self.safety)

    def _prune(self, dimension: str, now: float) -> None:
        events = self._events[dimension]
        cutoff = now - self.window
        index = 0
        while index < len(events) and events[index][0] <= cutoff:
            index += 1
        if index:
            del events[:index]

    def note_error(self, exc: Exception) -> None:
        """Apply a cooldown after a quota/rate-limit error from the Live API."""
        message = str(exc).lower()
        if any(marker in message for marker in QUOTA_ERROR_MARKERS):
            self._cooldown_until = max(self._cooldown_until, self._clock() + self.cooldown)

    async def acquire(
        self,
        requests: int = 1,
        tokens: int = 0,
        audio_tokens: int = 0,
    ) -> None:
        """Wait until one Live turn fits inside every known per-minute quota."""
        amounts = {
            "requests": max(0, int(requests)),
            "tokens": max(0, int(tokens)),
            "audio_tokens": max(0, int(audio_tokens)),
        }
        for dimension, amount in amounts.items():
            limit = self._limit(dimension)
            if limit is not None and amount > limit:
                raise LiveQuotaError(
                    f"One Live request needs {amount} {dimension}, above the "
                    f"effective per-minute limit of {limit} for "
                    f"{self.quota.label if self.quota else 'this model'}."
                )

        if self.quota is None:
            return

        while True:
            async with self._lock:
                now = self._clock()
                wait = max(0.0, self._cooldown_until - now)
                if wait <= 0:
                    for dimension, amount in amounts.items():
                        self._prune(dimension, now)
                        limit = self._limit(dimension)
                        if limit is None:
                            continue
                        used = sum(value for _, value in self._events[dimension])
                        if used + amount > limit:
                            oldest = self._events[dimension][0][0]
                            wait = max(wait, self.window - (now - oldest) + 0.01)
                    if wait <= 0:
                        for dimension, amount in amounts.items():
                            self._events[dimension].append((now, amount))
                        return
            await self._sleep(wait)
