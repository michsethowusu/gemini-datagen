"""Reusable Gemini Live text-generation runner and batch recipes.

Some Live models have no TEXT response modality, so text workflows use AUDIO
responses with output audio transcription. This module keeps that interaction,
per-key quota limiting, batching, retries and JSON parsing in one place so the
article/commentary style generators can share the same implementation.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import random
import re
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from .live_limits import (DEFAULT_COOLDOWN, DEFAULT_SAFETY, LiveQuotaLimiter,
                          estimate_output_audio_tokens, estimate_text_tokens,
                          quota_for)


@dataclass
class LiveTextConfig:
    api_keys: List[str]
    model: str = "gemini-3.8-live"
    workers_per_key: int = 2
    max_retries: int = 3
    request_timeout: float = 300.0
    quota_safety: float = DEFAULT_SAFETY
    quota_cooldown: float = DEFAULT_COOLDOWN
    quota_strict: bool = False
    voice: Optional[str] = "Puck"
    session_pool: bool = True
    session_turns: int = 50
    context_window_compression: bool = True
    trigger_tokens: int = 104857
    sliding_window_tokens: int = 52428
    api_version: Optional[str] = None
    client_factory: Optional[Callable[[str], Any]] = None
    connect_config_factory: Optional[Callable[[], Any]] = None


@dataclass
class BatchResult:
    key: str
    rows: List[dict]
    raw: str
    key_index: int


@dataclass
class TextRunSummary:
    total: int
    done: int = 0
    failed: int = 0
    skipped: int = 0
    results: List[BatchResult] = field(default_factory=list)


@dataclass(frozen=True)
class JsonRecipe:
    name: str
    batch_size: int
    response_key: Optional[str]
    prompt_builder: Callable[[List[dict]], str]
    batch_key: Callable[[List[dict]], str]
    output_tokens: int = 0
    validator: Optional[Callable[[List[dict], List[dict]], bool]] = None
    row_mapper: Optional[Callable[[dict, List[dict]], List[dict]]] = None


def parse_json_response(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    def loads(value: str):
        return json.loads(value, strict=False)

    try:
        return loads(text)
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidate = match.group(0)
        try:
            return loads(candidate)
        except Exception:
            return loads(re.sub(r",\s*([\}\]])", r"\1", candidate))

    raise ValueError(f"Could not parse valid JSON from text (len={len(raw_text)}): {raw_text[:150]}...")


class _SessionEntry:
    """One open Live websocket plus its turn count (retired after too many)."""

    __slots__ = ("ctx", "session", "turns")

    def __init__(self, ctx, session):
        self.ctx = ctx
        self.session = session
        self.turns = 0

    async def close(self) -> None:
        try:
            await self.ctx.__aexit__(None, None, None)
        except Exception:  # noqa: BLE001
            pass          # a socket that is already gone is still closed


class LiveTextRunner:
    """Run Gemini Live text jobs across API keys with per-key quota limiting.

    Websockets are pooled per key (`session_pool`, retired after
    `session_turns` turns): connecting per request cost ~2x throughput on
    many-short-item jobs, so the default keeps sessions open across turns,
    exactly like the TTS backend does. Set `session_pool=False` to go back to
    one connection per request.
    """

    def __init__(self, config: LiveTextConfig):
        if not config.api_keys:
            raise ValueError("LiveTextConfig needs at least one API key")
        self.config = config
        self._genai = None
        self._types = None
        if config.client_factory is None:
            from google import genai
            from google.genai import types
            self._genai = genai
            self._types = types

        self.clients: List[Any] = []
        for key in config.api_keys:
            if config.client_factory is not None:
                self.clients.append(config.client_factory(key))
            elif config.api_version:
                self.clients.append(self._genai.Client(
                    api_key=key, http_options={"api_version": config.api_version}))
            else:
                self.clients.append(self._genai.Client(api_key=key))

        quota = quota_for(config.model, strict=config.quota_strict)
        self.limiters = [
            LiveQuotaLimiter(quota, safety=config.quota_safety, cooldown=config.quota_cooldown)
            for _ in config.api_keys
        ]
        self.semaphores = [
            asyncio.Semaphore(max(1, int(config.workers_per_key)))
            for _ in config.api_keys
        ]
        self._pool: List[List[_SessionEntry]] = [[] for _ in config.api_keys]

    def _connect_config(self):
        if self.config.connect_config_factory is not None:
            return self.config.connect_config_factory()
        types = self._types
        kwargs = dict(
            response_modalities=[types.Modality.AUDIO],
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )
        if self.config.voice:
            kwargs["speech_config"] = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.config.voice)))
        if self.config.context_window_compression:
            kwargs["context_window_compression"] = types.ContextWindowCompressionConfig(
                trigger_tokens=self.config.trigger_tokens,
                sliding_window=types.SlidingWindow(
                    target_tokens=self.config.sliding_window_tokens),
            )
        return types.LiveConnectConfig(**kwargs)

    async def _pool_get(self, key_index: int) -> _SessionEntry:
        """Take a pooled open session for this key, or connect a fresh one."""
        pool = self._pool[key_index]
        while pool:
            entry = pool.pop()
            if entry.turns < self.config.session_turns:
                return entry
            await entry.close()   # retire a long-lived session: Live keeps the
        ctx = self.clients[key_index].aio.live.connect(          # whole turn history
            model=self.config.model, config=self._connect_config())
        return _SessionEntry(ctx, await ctx.__aenter__())

    async def _pool_put(self, key_index: int, entry: _SessionEntry) -> None:
        if len(self._pool[key_index]) >= max(1, int(self.config.workers_per_key)):
            await entry.close()
        else:
            self._pool[key_index].append(entry)

    async def _turn(self, entry: _SessionEntry, prompt: str) -> str:
        if self._types is not None:
            await entry.session.send_client_content(
                turns=self._types.Content(
                    role="user", parts=[self._types.Part(text=prompt)]),
                turn_complete=True,
            )
        else:
            await entry.session.send_client_content(prompt)
        chunks = []
        async for message in entry.session.receive():
            sc = message.server_content
            if not sc:
                continue
            if sc.output_transcription and sc.output_transcription.text:
                chunks.append(sc.output_transcription.text)
            if sc.turn_complete:
                break
        entry.turns += 1
        return "".join(chunks).strip()

    async def generate_text(self, prompt: str, recipe: JsonRecipe, key_index: int = 0) -> str:
        limiter = self.limiters[key_index]
        output_tokens = max(
            recipe.output_tokens,
            estimate_output_audio_tokens(prompt),
        )
        await limiter.acquire(
            requests=1,
            tokens=estimate_text_tokens(prompt),
            audio_tokens=output_tokens,
        )
        try:
            if not self.config.session_pool:
                # legacy: a fresh websocket per request
                ctx = self.clients[key_index].aio.live.connect(
                    model=self.config.model, config=self._connect_config())
                entry = _SessionEntry(ctx, await ctx.__aenter__())
            else:
                entry = await self._pool_get(key_index)
            try:
                text = await self._turn(entry, prompt)
                if entry.turns >= self.config.session_turns:
                    await entry.close()
                else:
                    await self._pool_put(key_index, entry)
                return text
            except Exception:
                await entry.close()
                raise
        except Exception as exc:
            limiter.note_error(exc)
            raise

    async def run_batches(
        self,
        items: Sequence[dict],
        recipe: JsonRecipe,
        resume: Optional[Sequence[str]] = None,
        on_batch: Optional[Callable[[List[dict], List[dict], str], Any]] = None,
        on_error: Optional[Callable[[List[dict], Exception], Any]] = None,
        progress: Optional[Callable[[int, int, int, int], Any]] = None,
    ) -> TextRunSummary:
        batches = [list(items[i:i + recipe.batch_size])
                   for i in range(0, len(items), recipe.batch_size)]
        completed = set(resume or ())
        pending = [batch for batch in batches if recipe.batch_key(batch) not in completed]
        summary = TextRunSummary(total=len(batches), skipped=len(batches) - len(pending))
        counter_lock = asyncio.Lock()

        async def report() -> None:
            if progress is not None:
                result = progress(summary.done, summary.failed, summary.skipped, summary.total)
                if inspect.isawaitable(result):
                    await result

        await report()

        async def run_one(batch: List[dict], index: int) -> None:
            key_index = index % len(self.clients)
            prompt = recipe.prompt_builder(batch)
            batch_key = recipe.batch_key(batch)
            last_error: Optional[Exception] = None
            async with self.semaphores[key_index]:
                for attempt in range(1, self.config.max_retries + 1):
                    try:
                        raw = await asyncio.wait_for(
                            self.generate_text(prompt, recipe, key_index),
                            timeout=self.config.request_timeout,
                        )
                        if not raw:
                            raise ValueError("Empty response from Live API")
                        parsed = parse_json_response(raw)
                        if recipe.row_mapper is not None:
                            rows = recipe.row_mapper(parsed, batch)
                        else:
                            rows = parsed.get(recipe.response_key) if recipe.response_key else None
                        if not isinstance(rows, list) or not rows:
                            raise ValueError(f"No '{recipe.response_key}' list in parsed JSON")
                        if recipe.validator is not None and not recipe.validator(batch, rows):
                            raise ValueError(f"Invalid rows returned for {recipe.name}")
                        if on_batch is not None:
                            result = on_batch(batch, rows, raw)
                            if inspect.isawaitable(result):
                                await result
                        async with counter_lock:
                            summary.done += 1
                            summary.results.append(BatchResult(
                                key=batch_key, rows=rows, raw=raw, key_index=key_index))
                        await report()
                        return
                    except Exception as exc:
                        last_error = exc
                        if attempt >= self.config.max_retries:
                            break
                        delay = min(30.0, 2.0 * attempt) + random.random()
                        await asyncio.sleep(delay)

            if on_error is not None:
                result = on_error(batch, last_error or RuntimeError("unknown Live text error"))
                if inspect.isawaitable(result):
                    await result
            async with counter_lock:
                summary.failed += 1
            await report()

        await asyncio.gather(*(run_one(batch, index) for index, batch in enumerate(pending)))
        return summary


def make_article_prompt(articles_per_entity: int = 2) -> Callable[[List[dict]], str]:
    def build(batch: List[dict]) -> str:
        item = batch[0]
        entity = str(item.get("entity", ""))
        desc = str(item.get("description") or "").strip()
        context = f"Context: {desc}\n" if desc else ""
        examples = "\n".join(
            f'    {{"title": "article {i + 1} title", "article": "article {i + 1} text"}}'
            for i in range(articles_per_entity)
        )
        return (
            "You are writing Wikipedia-style encyclopedia articles about a Ghanaian named entity.\n\n"
            f'Entity: "{entity}"\n'
            f"{context}\n"
            f"Write {articles_per_entity} distinct Wikipedia-style articles about this entity. "
            "Each article must:\n"
            "- Be neutral, encyclopedic, factual English.\n"
            "- Start with a one-paragraph lead summary, then 2-4 short sections with headings.\n"
            "- Be about 250-350 words.\n"
            "- Not fabricate facts; if reliable information is limited, say so.\n"
            "- Not repeat the other article; take a different angle or emphasis, but stay factual.\n\n"
            "Return ONLY valid JSON in this exact structure (use \\n for line breaks inside strings):\n"
            "{\n"
            f'  "entity": {json.dumps(entity)},\n'
            '  "articles": [\n'
            f"{examples}\n"
            "  ]\n"
            "}"
        )
    return build


def make_twi_commentary_prompt(commentaries_per_entity: int = 2) -> Callable[[List[dict]], str]:
    def build(batch: List[dict]) -> str:
        item = batch[0]
        entity = str(item.get("entity", ""))
        desc = str(item.get("description") or "").strip()
        context = f"Context: {desc}\n" if desc else ""
        examples = "\n".join(
            f'    {{"commentary_id": {i + 1}, "persona": "e.g., Makola dwafoɔ / Trotro driver", '
            f'"commentary_twi": "Twi text of commentary {i + 1}"}}'
            for i in range(commentaries_per_entity)
        )
        return (
            "You are generating realistic, authentic street-level commentary and everyday opinions "
            "in CONTEMPORARY spoken Asante Twi (Akan) about a named entity.\n\n"
            f'Entity: "{entity}"\n'
            f"{context}\n"
            f"Generate {commentaries_per_entity} distinct, realistic commentaries from everyday "
            "Ghanaians about this entity.\n"
            "Requirements:\n"
            "- Language: Contemporary everyday spoken Asante Twi (Akan). It is completely natural "
            "and encouraged to mix in common English words where everyday Ghanaians naturally use them "
            "rather than forcing archaic or awkward Twi terms.\n"
            "- Voice & Persona: How Ghanaians actually talk on radio call-ins (Peace FM, Adom FM), "
            "in trotros, at taxi ranks, markets, or among youth.\n"
            "- Perspectives: One commentary can share a positive/supportive community perspective, "
            "and the other can express honest everyday complaints, advice, or street-level critique.\n"
            "- Length: 1 to 2 solid paragraphs per commentary (around 80-150 words each).\n"
            "- Return ONLY valid JSON in this exact structure (use \\n for line breaks inside strings):\n"
            "{\n"
            f'  "entity": {json.dumps(entity)},\n'
            '  "commentaries": [\n'
            f"{examples}\n"
            "  ]\n"
            "}"
        )
    return build


def article_recipe(articles_per_entity: int = 2, output_tokens: int = 8000) -> JsonRecipe:
    return JsonRecipe(
        name="entity_articles",
        batch_size=1,
        response_key="articles",
        prompt_builder=make_article_prompt(articles_per_entity),
        batch_key=lambda batch: str(batch[0].get("entity", "")),
        output_tokens=output_tokens,
        validator=lambda batch, rows: all(
            isinstance(row, dict) and row.get("title") and row.get("article")
            for row in rows
        ),
    )


def twi_commentary_recipe(commentaries_per_entity: int = 2, output_tokens: int = 4000) -> JsonRecipe:
    return JsonRecipe(
        name="entity_twi_commentary",
        batch_size=1,
        response_key="commentaries",
        prompt_builder=make_twi_commentary_prompt(commentaries_per_entity),
        batch_key=lambda batch: str(batch[0].get("entity", "")),
        output_tokens=output_tokens,
        validator=lambda batch, rows: all(
            isinstance(row, dict) and row.get("commentary_twi")
            for row in rows
        ),
    )


def _norm_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _keyed_values(parsed: dict, key: str) -> Any:
    if key in parsed:
        return parsed[key]
    normalized = _norm_key(key)
    for candidate, values in parsed.items():
        if _norm_key(candidate) == normalized:
            return values
    for candidate, values in parsed.items():
        candidate_norm = _norm_key(candidate)
        if candidate_norm and (candidate_norm in normalized or normalized in candidate_norm):
            return values
    return None


def _item_key(item: dict, *fields: str) -> str:
    for field_name in fields:
        value = item.get(field_name)
        if value:
            return str(value)
    return ""


def make_translation_prompt(batch: List[dict]) -> str:
    item = batch[0]
    entity = _item_key(item, "entity")
    articles = item.get("articles") or []
    prompt = (
        f"Translate the following {len(articles)} English Wikipedia-style articles for the Ghanaian named entity "
        f'"{entity}" into natural, authentic, grammatically correct Asante Twi (Akan).\n\n'
    )
    for article in articles:
        prompt += (
            f"--- ARTICLE {article.get('article_id', '')} ---\n"
            f"Title: {article.get('title', '')}\n"
            f"Body:\n{article.get('article', '')}\n\n"
        )
    skeleton_items = [
        '    {{"article_id": {}, "title_twi": "...", "article_twi": "..."}}'.format(
            json.dumps(str(article.get("article_id", "")))
        )
        for article in articles
    ]
    skeleton = "{\n" + f'  "entity": {json.dumps(entity)},\n' + \
        '  "translations": [\n' + ",\n".join(skeleton_items) + "\n  ]\n}"
    return prompt + (
        "Requirements:\n"
        "- Translate into fluent, natural, grammatically correct Asante Twi (Akan).\n"
        "- Preserve all section headings (### ...).\n"
        "- Do not summarize; translate the full factual content faithfully.\n"
        "- Return ONLY valid JSON in this exact structure (use \\n for line breaks inside strings):\n"
        f"{skeleton}"
    )


def translation_recipe(output_tokens: int = 24000) -> JsonRecipe:
    return JsonRecipe(
        name="entity_article_translation",
        batch_size=1,
        response_key="translations",
        prompt_builder=make_translation_prompt,
        batch_key=lambda batch: _item_key(batch[0], "entity"),
        output_tokens=output_tokens,
        validator=lambda batch, rows: all(
            isinstance(row, dict) and row.get("article_id") and row.get("article_twi")
            for row in rows
        ),
    )


def make_search_query_prompt(queries_per_term: int = 20) -> Callable[[List[dict]], str]:
    def build(batch: List[dict]) -> str:
        terms = [_item_key(item, "term", "entity", "query") for item in batch]
        terms_str = ", ".join(json.dumps(term) for term in terms[:-1])
        if len(terms) > 1:
            terms_str += f" and {json.dumps(terms[-1])}"
        elif terms:
            terms_str = json.dumps(terms[0])
        skeleton = "{\n" + ",\n".join(
            f'  {json.dumps(term)}: ["query 1", ... up to {queries_per_term} queries]'
            for term in terms
        ) + "\n}"
        return (
            f"Provide {queries_per_term} realistic Google search queries that an everyday Ghanaian "
            f"might search for each of the following terms: {terms_str}.\n\n"
            "Output the results in valid JSON format matching the structure below:\n\n"
            f"{skeleton}\n\n"
            "Return ONLY valid JSON."
        )
    return build


def search_query_rows(parsed: dict, batch: List[dict]) -> List[dict]:
    rows: List[dict] = []
    for item in batch:
        term = _item_key(item, "term", "entity", "query")
        values = _keyed_values(parsed, term)
        if not isinstance(values, list):
            continue
        for value in values:
            query = str(value).strip()
            if query:
                rows.append({"entity": term, "query": query})
    return rows


def search_query_recipe(batch_size: int = 5, queries_per_term: int = 20,
                        output_tokens: int = 8000) -> JsonRecipe:
    return JsonRecipe(
        name="entity_search_queries",
        batch_size=batch_size,
        response_key=None,
        prompt_builder=make_search_query_prompt(queries_per_term),
        batch_key=lambda batch: "|".join(
            _item_key(item, "term", "entity", "query") for item in batch
        ),
        output_tokens=output_tokens,
        validator=lambda batch, rows: {
            row.get("entity") for row in rows
        } == {
            _item_key(item, "term", "entity", "query") for item in batch
        },
        row_mapper=search_query_rows,
    )


def make_question_prompt(questions_per_query: int = 3) -> Callable[[List[dict]], str]:
    def build(batch: List[dict]) -> str:
        queries = [_item_key(item, "query") for item in batch]
        query_lines = "\n".join(f'- "{query}"' for query in queries)
        examples = ", ".join(f'"question {i + 1}"' for i in range(questions_per_query))
        skeleton = "{\n" + ",\n".join(
            f'  {json.dumps(query)}: [{examples}]' for query in queries
        ) + "\n}"
        return (
            "You are helping build a Ghanaian question-answering dataset. For each Google search query below, "
            f"write {questions_per_query} distinct, natural-language questions that an everyday Ghanaian user "
            "might actually be trying to answer when they type that query. Questions must be plain English, "
            "self-contained (repeat the key entity/topic), and reflect genuine information needs. "
            "Avoid generic or yes/no questions.\n\n"
            f"Search queries:\n{query_lines}\n\n"
            "Return ONLY valid JSON in this exact structure:\n"
            f"{skeleton}"
        )
    return build


def question_rows(parsed: dict, batch: List[dict]) -> List[dict]:
    rows: List[dict] = []
    for item in batch:
        query = _item_key(item, "query")
        values = _keyed_values(parsed, query)
        if not isinstance(values, list):
            continue
        questions = [str(value).strip() for value in values if str(value).strip()]
        if questions:
            rows.append({
                "query": query,
                "entities": item.get("entities") or [],
                "questions": questions,
            })
    return rows


def question_recipe(batch_size: int = 5, questions_per_query: int = 3,
                    output_tokens: int = 8000) -> JsonRecipe:
    return JsonRecipe(
        name="search_query_questions",
        batch_size=batch_size,
        response_key=None,
        prompt_builder=make_question_prompt(questions_per_query),
        batch_key=lambda batch: "|".join(_item_key(item, "query") for item in batch),
        output_tokens=output_tokens,
        validator=lambda batch, rows: {
            row.get("query") for row in rows
        } == {
            _item_key(item, "query") for item in batch
        },
        row_mapper=question_rows,
    )


# --------------------------------------------------------------------------
# Batch-item recipes: the one path for any "list of inputs -> list of outputs"
# text job over the Live API (translation, rewriting, classification, ...).
#
# The Live API has no TEXT response modality, so text jobs run with AUDIO
# responses and harvest the spoken transcript. A batch prompt therefore asks the
# model for a JSON object — it speaks it and the transcript parser reads it back
# (that is why `parse_json_response` tolerates fences and stray whitespace).
#
# Item contract (the whole API):
#   IN  : items = [{"id": <stable key the caller joins on>, "text": "..."}, ...]
#   OUT : {"translations": [{"id": <same id>, "<output_key>": "..."}, ...]}
# The runner calls `item_rows` (below) to zip the reply back onto the ids; a
# reply that misses an id, or returns a non-string, fails the batch and is
# retried rather than silently dropped.
#
# `gemini-3.5-live-translate-preview` is deliberately NOT the path here: it is
# the speech-translation model and only accepts realtime audio input, so any
# *text* translation must go through a general Live model with this recipe.

ITEM_SKELETON = (
    "Return ONLY valid JSON in this exact structure:\n"
    '{"translations": [{"id": <same id>, "<output_key>": "<value for that id>"}]}'
)


def make_item_prompt(instructions: str, batch: List[dict], output_key: str = "en") -> str:
    items = [{"id": i, "text": it.get("text", "")} for i, it in enumerate(batch)]
    skeleton = ITEM_SKELETON.replace("<output_key>", output_key)
    return (
        f"{instructions}\n\n"
        f'The user message is a JSON object with an "items" array of {len(batch)} items '
        "(do not read the JSON itself; treat it as the input data). Reply with ONLY the "
        f"JSON object described below, with one entry per item, same order and ids:\n\n"
        f'{{"items": {json.dumps(items, ensure_ascii=False)}}}\n\n'
        f"{skeleton}"
    )


def item_rows(parsed: dict, batch: List[dict], output_key: str = "en") -> List[dict]:
    """Zip the model's JSON reply back onto the batch ids (fuzzy key lookup)."""
    entries = _keyed_values(parsed, "translations")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"no 'translations' list in {str(parsed)[:150]}")
    by_id: Dict[Any, Any] = {}
    for entry in entries:
        if isinstance(entry, dict):
            by_id[entry.get("id")] = entry.get(output_key, entry.get("en"))
    rows: List[dict] = []
    for i, item in enumerate(batch):
        value = by_id.get(i, by_id.get(str(i)))
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing {output_key!r} for id {i}")
        rows.append({"id": item.get("id"), output_key: value.strip()})
    if len(rows) != len(batch):
        raise ValueError(f"got {len(rows)} rows for {len(batch)} items")
    return rows


def item_recipe(name: str, instructions: str, batch_size: int = 1,
                output_key: str = "en", output_tokens: int = 2048) -> JsonRecipe:
    """The generic batch-item recipe: `instructions` describes the task.

    See the module contract above: items in, `{"translations": [...]}` out.

    `batch_size=1` is the default because it is faster for the usual
    short-item workload. The model matters more than the batching:
    gemini-3.1-flash-live-preview ran ~5x faster than gemini-3.8-live at 44
    sessions on short transcripts; (translating transcripts, correcting ASR text): the
    reply is spoken audio, so a batch only adds speech time, while the JSON
    wrapper still pins the output to one parsable object. Batch larger only
    when each item is tiny and you need fewer requests, and only with pooled
    sessions (`session_pool=True`) — connecting per request halves throughput.
    """
    return JsonRecipe(
        name=name,
        batch_size=batch_size,
        response_key=None,
        prompt_builder=lambda batch: make_item_prompt(instructions, batch, output_key),
        batch_key=lambda batch: batch[0].get("id", ""),
        output_tokens=output_tokens,
        validator=lambda batch, rows: len(rows) == len(batch),
        row_mapper=lambda parsed, batch: item_rows(parsed, batch, output_key),
    )


def twi_to_english_recipe(batch_size: int = 1,
                          src: str = "Asante Twi (Akan)",
                          dst: str = "English") -> JsonRecipe:
    """Translate a batch of Twi speech transcripts into English via a Live model."""
    instructions = (
        f"You are a translator for Ghanaian speech transcripts, {src} to {dst}. "
        "The user sends a JSON object with an \"items\" array of transcripts. "
        f"Translate each item into natural, plain {dst}; keep proper nouns and any "
        f"already-{dst} words intact, and do not answer or comment on the content."
    )
    return item_recipe(
        name="batch_translation",
        instructions=instructions,
        batch_size=batch_size,
        output_key="en",
        output_tokens=2048,
    )
