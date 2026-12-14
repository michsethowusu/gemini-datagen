"""gemini-datagen — synthetic speech datasets for African languages.

    from gemini_datagen import RunConfig, run

    config = RunConfig(language="twi", sources=["corpus:twi"])
    config.select.max_sentences = 500
    run(config)
"""
import importlib
from typing import Any

__version__ = "0.1.0"

# Lazy exports (PEP 562): the TTS pipeline pulls torch and friends; text/Live
# users (and the API server) should not pay for that at import time.
_EXPORTS = {
    "RunConfig": ".config", "SelectConfig": ".config", "TTSConfig": ".config",
    "PackageConfig": ".config", "load": ".config", "from_dict": ".config",
    "Language": ".lang", "LanguageNotSupported": ".lang", "resolve": ".lang",
    "LiveQuota": ".live_limits", "LiveQuotaError": ".live_limits",
    "LiveQuotaLimiter": ".live_limits", "quota_for": ".live_limits",
    "validate_live_request": ".live_limits",
    "JsonRecipe": ".live_text", "LiveTextConfig": ".live_text",
    "LiveTextRunner": ".live_text", "TextRunSummary": ".live_text",
    "article_recipe": ".live_text", "question_recipe": ".live_text",
    "search_query_recipe": ".live_text", "translation_recipe": ".live_text",
    "twi_commentary_recipe": ".live_text", "item_recipe": ".live_text",
    "item_rows": ".live_text", "make_item_prompt": ".live_text",
    "twi_to_english_recipe": ".live_text",
    "Normaliser": ".normalise", "Selection": ".select",
    "run": ".pipeline", "stage_sources": ".pipeline", "stage_select": ".pipeline",
    "stage_synthesise": ".pipeline", "stage_package": ".pipeline",
    "generate_text": ".text", "generate_text_async": ".text",
    "transcribe_audio": ".transcribe", "transcribe_audio_async": ".transcribe",
    "resolve_transcribe_language_codes": ".transcribe",
}

__all__ = list(_EXPORTS) + ["__version__"]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
