"""gemini-datagen — synthetic speech datasets for African languages.

    from gemini_datagen import RunConfig, run

    config = RunConfig(language="twi", sources=["corpus:twi"])
    config.select.max_sentences = 500
    run(config)
"""
from .config import RunConfig, SelectConfig, TTSConfig, PackageConfig, load, from_dict
from .lang import Language, LanguageNotSupported, resolve
from .live_limits import (LiveQuota, LiveQuotaError, LiveQuotaLimiter,
                          quota_for, validate_live_request)
from .live_text import (JsonRecipe, LiveTextConfig, LiveTextRunner,
                        TextRunSummary, article_recipe, question_recipe,
                        search_query_recipe, translation_recipe,
                        twi_commentary_recipe, item_recipe, item_rows,
                        make_item_prompt, twi_to_english_recipe)
from .normalise import Normaliser
from .pipeline import run, stage_sources, stage_select, stage_synthesise, stage_package
from .select import Selection
from .text import generate_text, generate_text_async
from .transcribe import transcribe_audio, transcribe_audio_async, resolve_transcribe_language_codes

__version__ = "0.1.0"

__all__ = [
    "RunConfig", "SelectConfig", "TTSConfig", "PackageConfig",
    "load", "from_dict", "run",
    "stage_sources", "stage_select", "stage_synthesise", "stage_package",
    "Language", "LanguageNotSupported", "resolve", "Normaliser", "Selection",
    "LiveQuota", "LiveQuotaError", "LiveQuotaLimiter", "quota_for", "validate_live_request",
    "JsonRecipe", "LiveTextConfig", "LiveTextRunner", "TextRunSummary",
    "article_recipe", "twi_commentary_recipe", "translation_recipe",
    "search_query_recipe", "question_recipe",
    "item_recipe", "item_rows", "make_item_prompt", "twi_to_english_recipe",
    "generate_text", "generate_text_async",
    "transcribe_audio", "transcribe_audio_async", "resolve_transcribe_language_codes",
    "__version__",
]
