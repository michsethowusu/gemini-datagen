# gemini-datagen

**Turn [Google Gemini](https://ai.google.dev/gemini-api/docs) into a data-generation toolkit
for African languages — speech datasets, articles, Twi commentaries, and other Gemini Live
text jobs, with quota-aware batching built in.**

Most African languages have no recorded speech corpus. Gemini can speak many of them well
enough to bootstrap one, but a usable dataset is not just API calls: you need text in the
language, the *right* sentences rather than all of them, orthography the model reads
correctly, and output packaged so a trainer can consume it. This does all four around Gemini,
through either the **TTS** models or the **Live** API's native-audio models.

```bash
pip install "gemini-datagen[gemini]"
export GEMINI_API_KEY=...        # https://aistudio.google.com/apikey

gemini-datagen run examples/twi.yaml
```

**[Hear what it produces](https://huggingface.co/spaces/michsethowusu/gemini-datagen-demo)** —
one sample per language, 562 languages, a different voice each.

## What's around Gemini

| | |
|---|---|
| **The voice** | **Google Gemini**, [30 voices](#4--synthesise), your own API key. Two backends: [TTS](https://ai.google.dev/gemini-api/docs/speech-generation) (`gemini`, the reference — every dataset built with this tool so far was spoken by it) and the [Live API](https://ai.google.dev/gemini-api/docs/live) (`gemini-live`, a separate quota, better on several African languages). |
| **The text** | [africa-corpus-builder](https://github.com/AfriSpeech/africa-corpus-builder) — source text for **693 African languages**, so a language with no corpus of its own still has a starting point |
| **The orthography** | [africa-g2p](https://github.com/AfriSpeech/africa-g2p) — phoneme tables for **400 languages** (**408** once aliases resolve). Feeding Gemini a language's raw orthography gets you its guess at `ɔ`, `ɛ` and `ŋ`; feeding it the universal grapheme set gets you the sound |
| **The names** | [afriso](https://github.com/AfriSpeech/afriso) — resolves `Twi`, `tw`, `aka`, `Asante Twi` to one code all of the above agree on |
| **The selection** | Greedy set cover over phoneme units — on Twi, 4,141 candidate sentences reduced to 115 at full phoneme coverage. 97% fewer Gemini calls for the same coverage |

Gemini is the reference backend, not a dependency of the design — [swapping it
out](#adding-a-tts-backend) is one method and one line of config — but it is what this was
built on and tuned against, and the parts above exist because raw API calls alone did not
produce a dataset worth training on.

For **recorded** African speech rather than synthetic, use
[afrispeech-selector](https://github.com/AfriSpeech/afrispeech-selector).

---

## Which languages work

| | Languages | What you need to do |
|---|--:|---|
| **Ready** | **562** | Nothing. Name the language and run. |
| **Bring your own text** | 185 | Point a `file:` or `hf:` source at your own sentences. |
| **No G2P table** | 131 | Text is available; run with `--normalise none`. |

africa-g2p converts **747** African languages to universal orthography,
africa-corpus-builder has text for **693**, and **562 are in both** — those need nothing
from you but a name:

These counts are measured, not read off a list. africa-g2p exposes two different things —
`registry()`, its metadata table, and `available_languages()`, what it can actually convert —
and they are not the same size, because rule tables get added faster than metadata rows. Asking
the registry reported every language with a table but no description of itself as unsupported,
and the same key matching dropped eight more (Akan, Luo, Luwo, Mwan, Ngemba, Kamba, Malgache,
Tonga) that reach a table through an alias. africa-g2p also marks some languages as ones it
cannot yet write in universal; those are excluded rather than counted and left to fail at run
time. Readiness now asks whether the language really converts, so the number tracks africa-g2p as tables land instead of lagging a release behind.

```bash
gemini-datagen run --lang Zulu --source corpus:zul --out out/zul
```

**If your language has no corpus text, it still works — supply your own:**

```bash
gemini-datagen run --lang Afar --source file:my_afar_sentences.txt --out out/aar
gemini-datagen run --lang Afar --source hf:my-org/my-dataset#text  --out out/aar
```

Any source works for any language, and you can mix them. If there's no G2P table either, add
`--normalise none` and the TTS model gets your raw text — everything else in the pipeline is
unchanged.

Check where yours stands:

```bash
gemini-datagen langs --search zulu     # zul  Zulu  ready  Atlantic-Congo
gemini-datagen langs --ready           # the 562 that need nothing from you
```

Languages are matched by exact code only. Matching by name would add ~73 more, but it pairs
different languages that share an alternative name — Tunisian Arabic text under an Algerian
Arabic table, Basa of Cameroon under Basa of Nigeria — so those are left out rather than
shipped wrong.

---

## The pipeline

```
 source ──► select ──► normalise ──► synthesise ──► package
  text      phoneme      africa-g2p      TTS API     parquet + card
   │         cover          │              │            │
   └ corpus:twi             └ grapheme     └ resumable  └ push to the Hub
     hf:org/ds#col            or IPA         + retries
     file:x.txt
```

**1 · Source.** Combine any number of text sources; duplicates are dropped in first-seen order.

```yaml
sources:
  - corpus:twi                                               # africa-corpus-builder
  - hf:ghanaopenai/Ghana_English-Twi_Code-switching_Speech#transcript
  - file:my_sentences.txt
```

**2 · Select.** Greedy set cover over **phoneme** units (default) or **word** units: the fewest
sentences that still contain every sound. Every sentence dropped is a TTS call you don't pay for —
on Twi it cut a 4,141-sentence pool to 115 at full phoneme coverage.

```
  covered 208/208 phoneme units (100.0%) with 115 sentences
```

**3 · Normalise.** `africa-g2p` rewrites each sentence, then punctuation is reduced to `.` `?`
`!` `,` — the marks a voice uses for phrasing. Everything else (apostrophes, asterisks marking
proper nouns, hyphens, colons, quotes) is read as a pause or spelled out, so it goes. Stored as
`normalised_text` — it's what the TTS model is actually asked to speak.

| `--normalise` | Twi example | When |
|---|---|---|
| `universal` *(default)* | `ho bobea onyankopon` | Every phoneme written with the letter most African languages use for it (`ɔ`→`o`, `ɛ`→`e`). Plain `a-z` only — needs africa-g2p ≥ 0.2.3. |
| `grapheme` | `hɔ bɔbea onyankopɔn` | The language's own phoneme units, multigraphs (`ny`, `kp`) kept whole and special characters preserved. |
| `ipa` | `hɔ bɔbea oɲankʰopʰɔn` | Phonetic symbols — for phoneme-level ASR work, not for speech generation. |
| `none` | `hɔ bɔbea Onyankopɔn` | Send the raw text. Works for any language, G2P table or not. |

**Whichever you pick, look at the output before a full run.** Neither transform is right for every
language:

```
           universal                    grapheme
twi        na ho bobea            ✓     na hɔ bɔbea           ɔ/ɛ may be mispronounced
yor        ngi˥ i˩bɛ˩rɛ˩          ✗     ní ìbẹ̀rẹ̀              ✓
afr        eng die aarde khemaak  ✗     en die aarde gemaak   ✓
```

Universal is what the Ghana Twi dataset was built with and is the default, but it rewrites more
than it should in some languages. `--dry-run` prints the selection without spending any API
calls; `gemini-datagen card config.yaml` shows the transform that will be recorded:

```bash
gemini-datagen run --lang yor --source corpus:yor --normalise grapheme --dry-run
```

**4 · Synthesise.** Google Gemini TTS speaks the normalised transcript, in any of its
**30 voices**:

```bash
gemini-datagen voices            # Zephyr Bright, Kore Firm, Sulafat Warm, …
--voice Zephyr                        # the dataset's speaker (default)
--voice Sulafat                       # pick another after hearing it in the gallery
```

A dataset is **one voice**. `gemini-datagen voices` lists all 30, and the
[samples gallery](#samples-gallery) lets you hear each one before you commit a run to it.

**Two Gemini backends.** `gemini` is the TTS line; `gemini-live` drives the Live API's
conversational audio models, which sit on a **separate quota** and read several African
languages more faithfully:

```yaml
tts:
  backend: gemini-live
  model: models/gemini-2.5-flash-native-audio-latest
  voice: Zephyr
```

The Live models are conversational, so left alone they *answer* the transcript instead of
reading it. The backend pins them to reading with a system instruction (`tts.system_instruction`),
holds a pool of websocket sessions rather than reconnecting per clip, and retires each session
every `tts.session_turns` utterances so earlier sentences do not bleed into later reads.

Three Live models generate speech, and `gemini-datagen models` lists them with what a
probe actually found — one sentence in each of Twi, Ewe, Dagbani, Ga and Hausa, scored
against what the model said it spoke:

| `tts.model` | Probe | Notes |
|---|---|---|
| `models/gemini-2.5-flash-native-audio-latest` | 5/5 clean | Read every sentence back verbatim. Brighter — energy reaches ~9.7 kHz against ~5.6 kHz. |
| `models/gemini-3.1-flash-live-preview` **(default)** | 5/5 clean | Verbatim, and a little faster. What the sample gallery is built with. |
| `models/gemini-3.8-live` | 2/5 clean | Newest but weakest here: no transcript for Twi or Ewe, a 0.8s truncated clip for Dagbani. Probe your language first. |

`gemini-3.8-live-extended-thinking` additionally requires `tts.thinking_level`. The Live
API's other models are not speech generators and are deliberately absent:
`gemini-3.5-transcribe-live` is ASR, and `gemini-3.5-live-translate-preview` translates
rather than reads — the exact behaviour the system instruction exists to prevent.

A model outside this list still runs; the backend just notes that it has not been checked
on African languages.

**Live quotas: sessions, not just tokens.** A Live session is a websocket whose voice is
fixed when it connects, and Google limits how many sessions a project can hold open at
once. The backend therefore keeps at most `tts.concurrency` sessions open, closing an idle
session of another voice before opening a new one, and the runner processes clips grouped
by voice so sessions are reused. Before this, rotating through many voices left one idle
session per voice open, and every connect past the project's session limit failed with
`1011 … exceeded your current quota` even though the key's token and request quotas were
barely touched. If you see that error with tokens to spare, lower `tts.concurrency`.

**Per-minute quotas are enforced too.** Daily Live requests are unlimited on the quota pages,
but each model has a per-minute ceiling. The library keeps rolling 60-second windows for
requests, text tokens and audio tokens, estimates each turn before it opens a session, and
waits instead of sending a request that would cross a ceiling. A `429`/`1011` quota error also
puts the limiter into a cooldown so retries stop hammering a full window. The counters are
per process and per key; several processes sharing one key still need their own coordination,
so keep one process per key as below.

| Live model | Requests/min | Tokens/min | Audio tokens/min |
|---|---:|---:|---:|
| `gemini-3.1-flash-live-preview` | unlimited | 65,000 | unlimited |
| `gemini-3.5-live-translate-preview` | 20,000 | unlimited | unlimited |
| `gemini-3.5-transcribe-live` | unlimited | 20,000 | unlimited |
| `gemini-3.8-live` | unlimited | 65,000 | unlimited |

`tts.live_quota_safety` defaults to `0.9`, so the effective ceiling is 90% of the published
limit. `tts.live_quota_cooldown` defaults to 60 seconds. Set `tts.live_quota_strict: true` to
fail fast on an uncatalogued Live model; otherwise the request runs without a synthetic
ceiling. The same settings apply to `synth`, `text` and `transcribe`, and each command accepts
`--live-quota-strict`, `--live-quota-safety` and `--live-quota-cooldown`.

`gemini-datagen models` prints the enforced quota table.

What worked on free-tier keys (Nov 2026, ten Ghanaian languages):

| | |
|---|---|
| `tts.concurrency` | **3** per key: 240/240 clips, no quota errors, ~10 clips/min per key |
| Several keys | one process per key; keys from different Google Cloud projects have separate quotas |
| Token quota | differs per model: the quota page showed 1M tokens/min for 2.5 Flash Native Audio and 65K for 3 Flash Live and 3.8 Live |
| Speaking rate | vs real readers of the same languages, 20 sentences each: 2.5 Native Audio 0.76× (slow), 3 Flash Live 1.04×, 3.8 Live 0.93× with 6 of 20 outside 0.6–1.6× |

The standard TTS backend (`gemini`) on the free tier is limited to 3 requests per minute
per project, so a dataset of any size needs the Live backend or a paid tier.

**What the audio is.** Clips are written exactly as the API returns them — this tool does
no resampling, no re-encoding and no format conversion. Both Gemini backends return the
same thing:

| | |
|---|---|
| Container | WAV (a RIFF header is added; the API sends headerless PCM) |
| Encoding | 16-bit signed little-endian PCM |
| Sample rate | 24,000 Hz |
| Channels | 1 (mono) |

The Live API declares `audio/pcm;rate=24000`, the TTS models `audio/L16;rate=24000`. That
24 kHz is real rather than upsampled: the signal carries measurable energy above 8 kHz with
no cliff there, which is what a 16 kHz source stretched to 24 would show.

If your trainer wants 16 kHz or a compressed format, resample downstream — `ffmpeg`, `sox`
or `torchaudio` do it better than a wrapper here would, and keeping the original means the
dataset never bakes in a lossy step you cannot undo.

Async, rate-limited, and **resumable**: every finished clip writes its own
audio file plus a sidecar record, so an interrupted run restarts where it stopped. Retries back
off on 429s and empty responses.

**5 · Package.** Parquet shards with audio bytes embedded (the viewer plays them inline), a
`metadata.jsonl` manifest, an LJSpeech export for Piper/VITS/MeloTTS, and a dataset card
generated from the run config.

---

## Install

```bash
pip install gemini-datagen            # core
pip install "gemini-datagen[gemini]"  # + the Gemini TTS backend
pip install "gemini-datagen[hf]"      # + hf: text sources (pulls datasets)
```

`afriso` and `africa-corpus-builder` are not on PyPI yet:

```bash
pip install "afriso @ git+https://github.com/AfriSpeech/afriso"

git clone https://github.com/AfriSpeech/africa-corpus-builder
export AFRICA_CORPUS_PATH=$PWD/africa-corpus-builder
```

Both are optional. Without `afriso` you pass codes rather than names; without
africa-corpus-builder every source except `corpus:` still works.

---

## Usage

### Start from nothing

```bash
gemini-datagen init Yoruba          # writes yor.yaml
gemini-datagen run yor.yaml --dry-run   # select sentences, call no API
gemini-datagen run yor.yaml
```

### Or stay on the command line

```bash
gemini-datagen run \
  --lang Twi \
  --source corpus:twi \
  --cover phoneme \
  --max-sentences 2000 \
  --voice Zephyr \
  --out out/twi \
  --repo AfriSpeech/twi-synthetic-speech
```

### Samples gallery

**[Hear it: michsethowusu/gemini-datagen-demo](https://huggingface.co/spaces/michsethowusu/gemini-datagen-demo)**
— every language, in every voice. The page is built from this repo, so it has no repo of
its own:

```bash
gemini-datagen samples --limit 20          # generate clips into space/
gemini-datagen space                       # build space/index.html, preview locally
gemini-datagen space --repo org/my-samples # publish it

# Full voice matrix: clips in a dataset, the Space just streams them
gemini-datagen samples --all-voices
gemini-datagen space \
  --repo michsethowusu/gemini-datagen-demo \
  --audio-repo AfriSpeech/synthetic-voice-samples-africa
```

`--distinct` gives each voice its own sentence instead of repeating one. That turns the
gallery into a small speech dataset — 30 distinct sentences per language, one per voice —
at the cost of comparability, since the voices no longer read the same line.

`--audio-repo` puts the clips in a **dataset** repo and leaves the Space as just the page.
Once the gallery carries every voice for every language that is thousands of files and
hundreds of megabytes — which belongs somewhere people can load and cite, not buried in a
Space. The page then streams from the dataset.

`samples` covers every ready language by default and spreads the 30 voices evenly across
them, so the gallery is also the voice catalogue. `--all-voices` instead reads every language
in *every* voice — the same sentence throughout, which is what makes voices comparable, since
switching voice on a card changes the voice and nothing else. That is 30x the clips for the
same languages (~6,500 for the full set, a few hundred MB), so it is worth a `--limit` run
first. Clips are published as generated — 24 kHz mono WAV. `--compress` re-encodes them to 64k MP3, which is only worth it when the audio ships inside the Space rather than in a dataset.

```bash
gemini-datagen samples --all-voices --limit 3   # 3 languages x 30 voices, to preview
gemini-datagen samples --all-voices             # the full matrix
gemini-datagen samples --all-voices --distinct  # a different sentence per voice
```

### Text generation

Generate text directly through Gemini or the Gemini Live API:

```bash
# Via CLI
gemini-datagen text "Translate this English sentence to Twi: Good morning, how are you?"
gemini-datagen text --backend gemini-live --model gemini-3.8-live "Provide 10 search queries for Ghana"

# Or pipe in via stdin
echo "List 5 historical landmarks in Accra" | gemini-datagen text
```

```python
# In Python
from gemini_datagen import generate_text

response = generate_text(
    "Provide 10 realistic search queries about Ghana",
    backend="gemini-live",
    model="gemini-3.8-live",
)
print(response)
```

For larger text jobs, use the Live text recipes instead of hand-rolling workers. They keep
one websocket quota window per key, batch prompts, retry JSON parsing, and call you back with
validated rows to write wherever you want:

```python
import os

from gemini_datagen import LiveTextConfig, LiveTextRunner, article_recipe

config = LiveTextConfig(
    api_keys=[k.strip() for k in os.environ["GEMINI_KEYS"].split(",") if k.strip()],
    model="gemini-3.8-live",
    workers_per_key=2,
)
items = [{"entity": "Kumasi", "description": "A city in Ghana"}]

async def save(batch, rows, raw):
    print(batch[0]["entity"], rows)

runner = LiveTextRunner(config)
summary = await runner.run_batches(items, article_recipe(), on_batch=save)
```

`twi_commentary_recipe()` uses the same runner for Asante Twi street commentaries. Both
recipes generate two outputs per API call by default; pass a different count to change the
batch size.

### Batch-item recipes (any list-in / list-out text job)

The recipes above are shaped for one job each. For anything else — translation,
transcript correction, classification, summarisation — use the batch-item path, the one
general contract for Live text generation:

- **items in**: `[{"id": <your stable key>, "text": "..."}, ...]`
- **prompt**: `instructions` + the JSON item array
- **reply**: `{"translations": [{"id": <same id>, "<output_key>": "<value>"}, ...]}`,
  zipped back onto the ids by `item_rows` (missing id or non-string fails the batch and
  is retried — never silently dropped)
- **`batch_size=1` by default** — see the throughput note below

```python
import os

from gemini_datagen import LiveTextConfig, LiveTextRunner, item_recipe, twi_to_english_recipe

config = LiveTextConfig(
    api_keys=[k.strip() for k in os.environ["GEMINI_KEYS"].split(",") if k.strip()],
    model="gemini-3.8-live",          # see live_limits.CATALOG for quotas per model
    workers_per_key=2,                # Live sessions per key; quota limiter paces the rest
)

# Twi corpus transcripts -> English (the preset):
runner = LiveTextRunner(config)
summary = await runner.run_batches(
    items, twi_to_english_recipe(), on_batch=save, on_error=log_failures)

# Any other task: describe it and pick the output key:
recipe = item_recipe(
    name="simp",
    instructions="You correct Twi ASR transcripts. Fix spelling and punctuation; "
                 "keep wording verbatim. Never translate.",
    output_key="fixed",
)
summary = await runner.run_batches(items, recipe, on_batch=save)
# rows come back as [{"id": ..., "fixed": ...}] — join onto your ids and write anywhere.
```

**Throughput note (measured on an H200 with 11 paid keys):** for many *short* items
— translating or correcting transcripts — one item per request with pooled sessions beat
every batched variant, because the reply is spoken audio and a batch only adds speech
time: batch 12 with a fresh websocket per request ~9 rows/s, batch 1 with pooled
sessions ~11 rows/s at 2 workers/key and **~19.5 rows/s at 4 workers/key**. Keep
`session_pool=True` (the runner now pools websockets per key and retires them after
`session_turns` turns), prefer `workers_per_key=4`, and raise `batch_size` only when
your items are so short that extra requests cost more than the extra speech. The
`output_tokens` budget is also load-bearing: a bloated value makes the per-key quota
limiter reserve audio tokens that are never spoken (16384 strangled throughput to ~3
requests/min/key; 2048 covers a short reply).

Why not `gemini-3.5-live-translate-preview` for translation? It is the Live
speech-translation model: it only accepts realtime **audio** input and speaks the
translation, so text→text jobs must go through a general Live model with the recipe
above. What the recipe buys you on top of raw Live calls is the same machinery the
article/query jobs use: per-key rolling-minute quota enforcement (requests, tokens and
**audio tokens**, with a 0.9 safety margin), websocket-per-worker sessions, JSON-parse
retries, and id-keyed resume.

### HTTP API server (capacity-gated)

Serve the batch-item path as an HTTP API whose rate tracks the measured Live
throughput (sessions x keys):

```bash
# locally — config in a .env (or point DATAGEN_ENV at it); env vars still win
pip install "gemini-datagen[server]"
cat > .env <<'ENV'
GEMINI_KEYS=k1,k2,...
SERVICE_API_KEYS=gd_...   # omit to run open; generate: python -c "import secrets; print('gd_'+secrets.token_urlsafe(32))"
ENV
uvicorn gemini_datagen.server:app --port 8000

# or on Modal (one container so the session pool is shared)
pip install "gemini-datagen[modal]"
modal secret create gemini-datagen GEMINI_KEYS=k1,k2,... [SERVICE_API_KEYS=...]
modal deploy modal_app.py
```

Endpoints:

| | |
|---|---|
| `POST /v1/generate` | `{"instructions": "...", "items": [{"id","text"}], "output_key": "en"}` — returns `{"results": [{"id", "<output_key>"}], "failed": [...], "rows_per_second"}` |
| `GET /v1/capacity` | model, key count, session slots, measured rows/s over the last minute |
| `GET /health` | liveness |

With `SERVICE_API_KEYS` set, every call needs `Authorization: Bearer <token>`
(401 otherwise) — that is the whole public-exposure story: one key in the
`.env`, same token in the client.

The opener semaphore is `len(keys) x workers_per_key` slots at 80% — the
measured ceiling (`~17 rows/s` with 11 keys x 4 workers on
`gemini-3.1-flash-live-preview`) — so overload sheds with `429`-style 503s and
`/v1/capacity` instead of collapsing the pool. Items in one request are
processed concurrently and share the pool, so request size does not change
throughput.

### Audio transcription

Transcribe audio in real-time using the Gemini Live API (`models/gemini-3.5-transcribe-live`) with automatic BCP-47 language hint resolution across African languages:

```bash
# Via CLI
gemini-datagen transcribe audio.wav --lang twi
gemini-datagen transcribe audio.wav --lang yoruba --stream

# In Python
from gemini_datagen import transcribe_audio

transcript = transcribe_audio("audio.wav", language="twi")
print(transcript)
```

### One stage at a time

```bash
gemini-datagen select  config.yaml   # source + cover, writes sentences.txt
gemini-datagen synth   config.yaml   # synthesise (resumes by default)
gemini-datagen package config.yaml   # parquet + manifest + card
gemini-datagen push    config.yaml --repo org/name

gemini-datagen langs --ready         # languages that need no text from you
gemini-datagen langs --search yor    # what one language needs
gemini-datagen voices                # the 30 voices you can pick from
```

Interrupted? Run the same command again — finished clips are skipped.

### As a library

```python
from gemini_datagen import RunConfig, run

config = RunConfig(language="Twi", sources=["corpus:twi"], out="out/twi")
config.select.cover = "phoneme"
config.select.max_sentences = 2000
config.tts.voice = "Zephyr"

run(config)
```

Individual stages are importable too:

```python
from gemini_datagen import resolve, Normaliser, stage_sources, stage_select

language   = resolve("Twi")
normaliser = Normaliser(language, "grapheme")
sentences  = stage_sources(config, language)
selection  = stage_select(config, language, sentences, normaliser)

print(selection.coverage, len(selection.sentences))
```

---

## Configuration

```yaml
language: Twi                 # name, ISO 639-1/2/3 code, or alternative name
sources:                      # corpus: | hf: | file:
  - corpus:twi
normalise: universal          # universal | grapheme | ipa | none
out: out/twi

select:
  cover: phoneme              # phoneme | word | none
  min_freq: 1                 # only target units seen at least this often
  max_sentences: 12000
  min_chars: 20
  max_chars: 240
  seed: 0

tts:
  backend: gemini             # or gemini-live (see below)
  model: gemini-3.1-flash-tts-preview
  voice: Zephyr               # one speaker per dataset
  context: speak in {language} accent
  concurrency: 10
  rpm: 200                    # requests per minute, enforced
  max_retries: 5
  sample_rate: 24000
  api_key_env: GEMINI_API_KEY # the key is read from the environment, never the file

package:
  formats: [parquet, ljspeech]
  shard_target_mb: 190
  push_to: AfriSpeech/twi-synthetic-speech
  private: false
```

CLI flags override any field. API keys are read only from the environment — never
put one in a config file you intend to commit.

---

## Output

```
out/twi/
├── data/train-00000-of-00019.parquet   # audio bytes embedded, viewer-playable
├── metadata.jsonl                      # index, text, normalised_text, voice, shard
├── sentences.txt                       # the selected source sentences
├── README.md                           # generated dataset card
└── work/                               # per-clip audio + sidecars (resume state)
```

```python
from datasets import load_dataset
ds = load_dataset("parquet", data_files="out/twi/data/*.parquet", split="train")
ds[0]["audio"]["array"], ds[0]["text"], ds[0]["normalised_text"]
```

---

## Adding a TTS backend

A backend is one method. Register it and it becomes available as `tts.backend`:

```python
from gemini_datagen import tts
from gemini_datagen.tts.base import Clip, TTSBackend

class MyTTS(TTSBackend):
    name = "mytts"
    async def synth(self, text: str, voice: str) -> Clip:
        audio = await my_api(text, voice)          # bytes
        return Clip(audio=audio, mime_type="audio/wav",
                    sample_rate=self.config.sample_rate, voice=voice)

tts.register("mytts", lambda: MyTTS)
```

Raise `RetryableTTSError` for rate limits and transient failures; the runner backs off
and retries. Raise `TTSError` for anything permanent.

---

## A note on synthetic speech

Synthetic audio inherits the TTS model's accent and pronunciation errors, and a model trained
only on it learns those too. Listen to a sample before training, and mix in real recordings from
[afrispeech-selector](https://github.com/AfriSpeech/afrispeech-selector) where they exist. The
generated dataset card says plainly that the audio is model-generated — leave that in.

---

## Development

```bash
git clone https://github.com/michsethowusu/gemini-datagen
cd gemini-datagen
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

The test suite runs the whole pipeline end to end against a mock backend, so it needs
no API key and no network.

## Acknowledgements

- **[Google Gemini TTS](https://ai.google.dev/gemini-api/docs/speech-generation)** generates the
  audio. Clips produced with it are subject to
  [Google's API terms](https://ai.google.dev/gemini-api/terms); check them before publishing a
  dataset, and say plainly in the dataset card that the audio is model-generated — the generated
  card does.
- **[africa-g2p](https://github.com/AfriSpeech/africa-g2p)**, built on Hartell's
  *Alphabets of Africa* (UNESCO, 1993) and Omniglot, for phonemisation.
- **[africa-corpus-builder](https://github.com/AfriSpeech/africa-corpus-builder)** and
  **[afriso](https://github.com/AfriSpeech/afriso)** (SIL ISO 639-3 + Glottolog) for text and
  language metadata.

## License

MIT — the pipeline. Generated audio is yours subject to your TTS provider's terms, and source
text keeps the licence of its own corpus.
