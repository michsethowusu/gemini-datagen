import asyncio

import pytest

import gemini_datagen.live_limits as live_limits
from gemini_datagen.live_limits import (LiveQuota, LiveQuotaError,
                                          LiveQuotaLimiter, estimate_audio_tokens,
                                          estimate_text_tokens, quota_for,
                                          validate_live_request)


def _clock_and_sleep():
    now = [0.0]

    def clock():
        return now[0]

    async def sleep(delay):
        now[0] += delay

    return clock, sleep, now


def test_catalog_matches_reported_live_quota_table():
    assert quota_for("models/gemini-3.1-flash-live-preview").tokens_per_minute == 65_000
    assert quota_for("gemini-3-flash-live").tokens_per_minute == 65_000
    assert quota_for("models/gemini-3.5-live").requests_per_minute == 20_000
    assert quota_for("models/gemini-3.5-live-translate-preview").requests_per_minute == 20_000
    assert quota_for("models/gemini-3.5-transcribe-live").tokens_per_minute == 20_000
    assert quota_for("gemini-3.8-live").tokens_per_minute == 65_000
    assert quota_for("models/gemini-3.8-live-extended-thinking").tokens_per_minute == 65_000
    assert quota_for("models/unknown-live") is None


def test_strict_quota_for_unknown_model_fails():
    with pytest.raises(LiveQuotaError, match="No per-minute quota metadata"):
        quota_for("models/unknown-live", strict=True)


def test_single_request_over_quota_fails_before_api_call():
    with pytest.raises(LiveQuotaError, match="needs 20001 tokens"):
        validate_live_request(
            "models/gemini-3.5-transcribe-live",
            tokens=20_001,
            safety=1.0,
        )


def test_estimators_are_conservative():
    assert estimate_text_tokens("abcd") == 1
    assert estimate_text_tokens("abcde") == 2
    assert estimate_audio_tokens(24_000 * 2, sample_rate=24_000) == 25


def test_limiter_waits_for_rolling_minute_window():
    clock, sleep, now = _clock_and_sleep()
    limiter = LiveQuotaLimiter(
        LiveQuota("models/test", "Test", requests_per_minute=1),
        safety=1.0,
        cooldown=0.0,
        clock=clock,
        sleep=sleep,
    )

    async def scenario():
        await limiter.acquire()
        await limiter.acquire()

    asyncio.run(scenario())
    assert now[0] >= 60.0


def test_quota_error_applies_cooldown():
    clock, sleep, now = _clock_and_sleep()
    limiter = LiveQuotaLimiter(
        LiveQuota("models/test", "Test", requests_per_minute=100),
        cooldown=30.0,
        clock=clock,
        sleep=sleep,
    )
    limiter.note_error(RuntimeError("429 RESOURCE_EXHAUSTED"))

    asyncio.run(limiter.acquire())
    assert now[0] >= 30.0


def test_live_request_validation_is_exported():
    assert live_limits.validate_live_request is validate_live_request
