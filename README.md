# Whisper.cpp Speech-to-Text Starter: Local Transcription in Python

[![CI](https://github.com/BoilerShelf/whisper-cpp-speech-to-text-starter/actions/workflows/ci.yml/badge.svg)](https://github.com/BoilerShelf/whisper-cpp-speech-to-text-starter/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Local speech-to-text in Python with whisper.cpp: transcribe audio files on your own CPU with the `base.en` model. It is a small command-line tool and importable module for developers who want offline transcription with no API key, GPU or cloud service.

Need the full application? See [BoilerShelf Voice Chatbot](https://www.boilershelf.com/store/ai-chatbots/boilershelf-voice-chatbot?utm_source=github&utm_medium=readme&utm_campaign=whisper-cpp-speech-to-text-starter).

![Terminal showing a short WAV clip transcribed locally by whisper.cpp](docs/screenshot.png)

## Features

- Local transcription with [`whisper.cpp`](https://github.com/ggerganov/whisper.cpp) through `pywhispercpp`. No PyTorch, no GPU, no database, no web server.
- No API key needed. The audio never leaves your machine.
- A 16 kHz mono WAV runs with no extra tools. Other formats convert automatically when `ffmpeg` is installed.
- Text or JSON output, stable error codes and exit codes, so a script can read the result.
- Typed settings, swappable engine interfaces and an offline test suite of 47 tests.
- An optional single-turn reply from Groq through LangChain. Without a key the reply is a mock (`"You said: ..."`).

**Stack:** Python 3.12, whisper.cpp (`pywhispercpp`), pydantic-settings, LangChain Groq (optional), uv, pytest.

## Quick start: transcribe audio with whisper.cpp in Python

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). `ffmpeg` is optional and only needed for input that is not a 16 kHz mono WAV.

```bash
git clone https://github.com/BoilerShelf/whisper-cpp-speech-to-text-starter.git
cd whisper-cpp-speech-to-text-starter/backend
uv sync
uv run python scripts/download_model.py     # the base.en model, about 141 MB, saved to backend/models/
uv run python main.py recording.wav         # the path to your own audio file
uv run python main.py recording.wav --json
```

The kit does not include an audio file. Record a short English sentence (up to 30 seconds) on your phone or computer, copy the file into `backend/`, and use its name in place of `recording.wav`. Phone recordings such as `.m4a` need `ffmpeg`.

You should see the transcript of your recording and a mock reply, in the same layout as the screenshot above.

If you turn on Groq replies, the transcript text (never the audio) is sent to Groq, and Groq's own pricing and limits apply.

## How it works: from audio file to transcript

```mermaid
flowchart TD
    A[Audio file<br/>wav / mp3 / m4a / ogg / flac / webm / mp4] --> B{16 kHz mono<br/>16-bit WAV?}
    B -- Yes --> D[whisper.cpp base.en<br/>local CPU]
    B -- No --> C[ffmpeg auto-convert<br/>temp WAV, auto-deleted]
    C --> D
    D --> E[Transcript]
    E --> F[Reply engine<br/>Mock by default, optional Groq]
    F --> G[Text or JSON output]
```

The input is checked for existence, extension, size and duration before any processing. Temporary converted files are always deleted, even if transcription fails.

## Audio handling: WAV fast path and ffmpeg

| Input                                                   | What happens                                                 | `ffmpeg` needed? |
| ------------------------------------------------------- | ------------------------------------------------------------ | :----------------: |
| 16 kHz, mono, 16-bit PCM `.wav`                       | Validated and sent straight to Whisper (**fast path**) |         No         |
| Other `.wav` (44.1/48 kHz, stereo)                    | Auto-converted to a temp 16 kHz mono WAV                     |        Yes        |
| `.mp3` `.m4a` `.ogg` `.flac` `.webm` `.mp4` | Auto-converted (video stripped with `-vn`)                 |        Yes        |


## Configuration

Copy `backend/.env.example` to `backend/.env` to override defaults (optional):

| Variable                | Default                 | Description                                                                           |
| ----------------------- | ----------------------- | ------------------------------------------------------------------------------------- |
| `STT_ENGINE`          | `whisper`             | `whisper` (real) or `mock` (instant, for tests)                                   |
| `WHISPER_MODEL`       | `base.en`             | `whisper.cpp` model identifier                                                      |
| `MODELS_DIR`          | `backend/models`      | Where model weights are stored (git-ignored)                                          |
| `WHISPER_THREADS`     | `4`                   | CPU threads used for inference                                                        |
| `MAX_AUDIO_SECONDS`   | `30`                  | Maximum audio duration                                                                |
| `MAX_AUDIO_SIZE_MB`   | `10`                  | Maximum input file size                                                               |
| `LLM_PROVIDER`        | `auto`                | `auto` (uses Groq if `GROQ_API_KEY` is set, else `mock`), `mock`, or `groq` |
| `GROQ_API_KEY`        | *(empty)*             | Optional API key from [Groq Console](https://console.groq.com/) for real AI answers    |
| `GROQ_MODEL`          | `openai/gpt-oss-120b` | Groq model used when `GROQ_API_KEY` is set                                          |
| `LLM_TIMEOUT_SECONDS` | `30`                  | Timeout for each Groq attempt (a failed request is retried up to 2 times)             |

**Groq replies (optional).** They use LangChain's `ChatGroq`, which `uv sync` installs. Add a `GROQ_API_KEY` to turn them on.

**Groq model options.** Set `GROQ_MODEL` in `backend/.env` to any of these:

| Model                   | Groq status | Notes                             |
| ----------------------- | ----------- | --------------------------------- |
| `openai/gpt-oss-120b` | Production  | Default, larger model             |
| `openai/gpt-oss-20b`  | Production  | Faster and cheaper                |
| `qwen/qwen3.8-27b`    | Preview     | May be changed or removed by Groq |

Checked December 2026. See [Groq's model list](https://console.groq.com/docs/models) for current availability.

## CLI reference

```bash
uv run python main.py <audio_path> [--json] [--engine whisper|mock] [--llm auto|mock|groq] [--verbose]
```

| Flag          | Description                                                              |
| ------------- | ------------------------------------------------------------------------ |
| `--json`    | Print structured JSON instead of text                                    |
| `--engine`  | Override `STT_ENGINE` for this run (`mock` needs no model)           |
| `--llm`     | Override `LLM_PROVIDER` for this run (`auto`, `mock`, or `groq`) |
| `--verbose` | Show underlying `whisper.cpp` C++ logs (hidden by default)             |

## Output format

```json
{
  "transcript": "Hello, how can I help you today?",
  "llm_response": "You said: Hello, how can I help you today?",
  "llm_provider": "mock",
  "stt_model": "whisper.cpp base.en",
  "audio_file": "recording.wav",
  "audio_duration_seconds": 2.33,
  "processing_time_ms": 1194,
  "audio_converted": false
}
```

| Field                               | Meaning                                                                                                     |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `transcript`                      | Text recognized from the audio                                                                              |
| `llm_response` / `llm_provider` | Reply text and its provider (`mock` or `groq`). `llm_response` is `null` if the Groq request failed |
| `stt_model`                       | Speech model used                                                                                           |
| `audio_file`                      | Input file name                                                                                             |
| `audio_duration_seconds`          | Length of the audio                                                                                         |
| `processing_time_ms`              | Transcription time on your CPU                                                                              |
| `audio_converted`                 | `true` if `ffmpeg` conversion was needed                                                                |

## Error codes and exit codes

Errors are printed to `stderr` (as JSON when `--json` is set) with a stable code:

| Code                         | Cause                                                                  |
| ---------------------------- | ---------------------------------------------------------------------- |
| `CONFIG_INVALID`           | A setting in `.env` or the environment has an invalid value          |
| `AUDIO_NOT_FOUND`          | File path does not exist                                               |
| `AUDIO_FORMAT_UNSUPPORTED` | Wrong extension, empty, corrupt, or failed conversion                  |
| `AUDIO_TOO_LARGE`          | Over `MAX_AUDIO_SIZE_MB`                                             |
| `AUDIO_TOO_LONG`           | Over `MAX_AUDIO_SECONDS`                                             |
| `FFMPEG_NOT_FOUND`         | Non-WAV input but `ffmpeg` is not installed                          |
| `MODEL_NOT_READY`          | Model weights missing or incomplete. Run `scripts/download_model.py` |
| `NO_SPEECH_DETECTED`       | Silence, or only non-speech sounds such as music                       |
| `STT_FAILED`               | Unexpected transcription failure                                       |
| `PROVIDER_KEY_MISSING`     | `LLM_PROVIDER=groq` set without `GROQ_API_KEY`                     |
| `LLM_FAILED`               | Groq request, auth, or response error                                  |

| Exit code | Meaning                       |
| :-------: | ----------------------------- |
|   `0`   | Success                       |
|   `1`   | Input / validation error      |
|   `2`   | Model, Groq, or runtime error |

If only the Groq reply fails, the transcript is still printed to `stdout`, the `LLM_FAILED` error goes to `stderr`, and the exit code is `2`.

## Use it as a Python library

```python
from pathlib import Path
from src.audio import prepare_audio
from src.config import load_settings
from src.stt import create_stt_engine

engine = create_stt_engine(load_settings())

with prepare_audio(Path("recording.wav")) as audio:
    result = engine.transcribe(audio)
    print(result.transcript, result.processing_time_ms)
```

## Project layout

```text
whisper-cpp-speech-to-text-starter/
├── .github/workflows/ci.yml     # CI: lint, format check, tests and a secret scan
├── docs/screenshot.png          # Screenshot used in this README
├── LICENSE                      # MIT license
├── README.md
└── backend/
    ├── main.py                  # CLI entry point (argparse)
    ├── pyproject.toml           # Dependencies (pywhispercpp, pydantic-settings, langchain-groq)
    ├── uv.lock                  # Locked dependency tree
    ├── .env.example             # Configuration template
    ├── src/
    │   ├── config.py            # Typed settings (pydantic-settings)
    │   ├── errors.py            # Exception hierarchy with machine-readable codes
    │   ├── audio.py             # Validation, WAV fast path, ffmpeg fallback
    │   ├── stt.py               # STTEngine protocol, WhisperSTTEngine, MockSTTEngine
    │   └── llm.py               # LLMEngine protocol, MockLLMEngine, GroqLLMEngine
    ├── scripts/download_model.py  # Model downloader (reports size and time)
    └── tests/                   # Offline pytest suite (47 tests)
```

## Benchmarks

Measured on **AMD Ryzen 5 PRO 5650U** (Linux x86_64, November 2026):

| Metric                               | Value                      |
| ------------------------------------ | -------------------------- |
| Model weights (`ggml-base.en.bin`) | 141.1 MB                   |
| First-time model download            | ~177 s (network dependent) |
| Test clip duration                   | 2.33 s                     |
| CPU transcription latency            | ~950 to 1,300 ms           |
| Cloud speech API cost                | $0.00                      |

## Run the tests

```bash
cd backend
uv run pytest                  # 47 tests
uv run ruff check .            # lint
uv run ruff format --check .   # format
```

The suite runs offline in a few seconds with the mock engine and needs no model download. It covers audio validation, size and duration limits, the fast path and conversion, temp-file cleanup, engine behavior, and CLI output and exit codes. CI runs the linter, the format check, the tests on Ubuntu and macOS, and a secret scan.

## What is not included

This starter covers voice input only. It has no spoken replies, web API, browser interface, conversation memory, database or authentication. The default model is English only. This starter stays small on purpose.

## Free kit or full kit

| | This free kit | [BoilerShelf Voice Chatbot](https://www.boilershelf.com/store/ai-chatbots/boilershelf-voice-chatbot?utm_source=github&utm_medium=readme&utm_campaign=whisper-cpp-speech-to-text-starter) |
|---|---|---|
| Interface | Command line and Python module | FastAPI backend and Next.js web app |
| Replies | Text; an optional single reply from Groq | Text and speech, with a LangChain agent on Groq |
| Speech synthesis | None | Kokoro-82M on your own machine |
| Conversations | Not saved | Saved in MongoDB or PostgreSQL |
| Accounts | None | WithAuth editions add sign-in |

The full kit column comes from its product page. Editions differ.

## FAQ

**Does it need an API key or a GPU?**
No. Transcription runs on your CPU with whisper.cpp. A key is only needed if you want real Groq replies instead of the mock reply.

**Does my audio leave my machine?**
No. If you turn on Groq replies, the transcript text is sent to Groq. The audio is not.

**Which audio formats does it accept?**
A 16 kHz mono 16-bit WAV runs directly. WAV files with other settings, and mp3, m4a, ogg, flac, webm and mp4, convert automatically when `ffmpeg` is installed.

**Can I transcribe languages other than English?**
Not with the default `base.en` model, which is English only.

**Can I use it in a commercial project?**
Yes. The starter code is MIT licensed. `pywhispercpp`, `whisper.cpp` and the Whisper `base.en` weights keep their own open-source licenses.

## Learn more

- Guide: [Build a Voice Chatbot With Whisper, Kokoro and FastAPI](https://www.boilershelf.com/articles/build-voice-chatbot-whisper-kokoro-fastapi?utm_source=github&utm_medium=readme&utm_campaign=whisper-cpp-speech-to-text-starter)
- Full application: [BoilerShelf Voice Chatbot](https://www.boilershelf.com/store/ai-chatbots/boilershelf-voice-chatbot?utm_source=github&utm_medium=readme&utm_campaign=whisper-cpp-speech-to-text-starter) is paid source code that adds spoken replies, a FastAPI backend, conversation memory and a Next.js frontend.
- All kits: [boilershelf.com](https://www.boilershelf.com/?utm_source=github&utm_medium=readme&utm_campaign=whisper-cpp-speech-to-text-starter)

## Contributing

Bug reports and small fixes are welcome. Please open an issue before a large change.

## License

MIT. See [LICENSE](LICENSE). This covers the starter source code only.
