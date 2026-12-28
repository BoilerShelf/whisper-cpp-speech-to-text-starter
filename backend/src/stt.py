import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .audio import AudioInfo
from .config import Settings
from .errors import EmptyTranscriptError, ModelNotReadyError, TranscriptionError

# Every ggml model file starts with these bytes
_GGML_MAGIC = b"lmgg"
# Exact size of the default model, used to detect a cut-off download
_MODEL_SIZES = {"base.en": 147_964_211}

# Whisper writes non-speech sounds as markers, such as [BLANK_AUDIO] or (music)
_NON_SPEECH_MARKER = re.compile(r"\[[^\]]*\]|\([^)]*\)")


def is_model_file_valid(path: Path, model_id: str) -> bool:
    """Check the file header, and the exact size when it is known for this model."""
    if not path.is_file():
        return False
    expected_size = _MODEL_SIZES.get(model_id)
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    with path.open("rb") as f:
        return f.read(len(_GGML_MAGIC)) == _GGML_MAGIC


def clean_transcript(text: str) -> str:
    """Normalize whitespace and return an empty string when there is no speech."""
    text = " ".join(text.replace("[BLANK_AUDIO]", " ").split())
    spoken = _NON_SPEECH_MARKER.sub("", text)
    return text if any(char.isalnum() for char in spoken) else ""


@dataclass
class TranscriptionResult:
    transcript: str
    model_name: str
    audio_duration_seconds: float
    processing_time_ms: int


class STTEngine(Protocol):
    @property
    def model_name(self) -> str: ...

    def transcribe(self, audio_info: AudioInfo) -> TranscriptionResult: ...


class WhisperSTTEngine:
    def __init__(
        self,
        model_id: str = "base.en",
        models_dir: Path | str = "./models",
        n_threads: int = 4,
        verbose: bool = False,
    ):
        self.model_id = model_id
        self.models_dir = Path(models_dir).resolve()
        self.n_threads = n_threads
        self.verbose = verbose
        self._model = None

    @property
    def model_name(self) -> str:
        return f"whisper.cpp {self.model_id}"

    def _get_model(self):
        if self._model is None:
            expected_weights = self.models_dir / f"ggml-{self.model_id}.bin"
            if not expected_weights.exists():
                raise ModelNotReadyError(
                    f"Model weights not found at '{expected_weights}'. "
                    "Run 'uv run python scripts/download_model.py' to download the model."
                )
            # whisper.cpp can crash the whole process on a cut-off file, so check it first
            if not is_model_file_valid(expected_weights, self.model_id):
                raise ModelNotReadyError(
                    f"Model file '{expected_weights}' is incomplete or invalid. "
                    "Run 'uv run python scripts/download_model.py' to download it again."
                )
            try:
                from pywhispercpp.model import Model

                self._model = Model(
                    self.model_id,
                    models_dir=str(self.models_dir),
                    n_threads=self.n_threads,
                    # CPU only. On some Macs the GPU returns wrong text.
                    context_params={"use_gpu": False},
                    redirect_whispercpp_logs_to=False if self.verbose else None,
                    print_progress=self.verbose,
                    print_realtime=False,
                    print_timestamps=False,
                )
            except Exception as e:
                raise TranscriptionError(f"Failed to load whisper.cpp model: {e}") from e
        return self._model

    def transcribe(self, audio_info: AudioInfo) -> TranscriptionResult:
        model = self._get_model()
        start = time.perf_counter()
        try:
            segments = model.transcribe(str(audio_info.wav_path))
            text = clean_transcript(" ".join(seg.text for seg in segments))
        except Exception as e:
            raise TranscriptionError(f"Transcription failed: {e}") from e

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        if not text:
            raise EmptyTranscriptError("No speech detected in audio.")

        return TranscriptionResult(
            transcript=text,
            model_name=self.model_name,
            audio_duration_seconds=round(audio_info.duration_seconds, 2),
            processing_time_ms=elapsed_ms,
        )


class MockSTTEngine:
    def __init__(
        self,
        mock_transcript: str = "what time do you open on saturday",
        latency_ms: int = 35,
    ):
        self._transcript = mock_transcript
        self._latency_ms = latency_ms

    @property
    def model_name(self) -> str:
        return "mock-whisper"

    def transcribe(self, audio_info: AudioInfo) -> TranscriptionResult:
        if not self._transcript or not self._transcript.strip():
            raise EmptyTranscriptError("No speech detected in audio.")

        return TranscriptionResult(
            transcript=self._transcript,
            model_name=self.model_name,
            audio_duration_seconds=round(audio_info.duration_seconds, 2),
            processing_time_ms=self._latency_ms,
        )


def create_stt_engine(settings: Settings, verbose: bool = False) -> STTEngine:
    if settings.STT_ENGINE.lower() == "mock":
        return MockSTTEngine()
    return WhisperSTTEngine(
        model_id=settings.WHISPER_MODEL,
        models_dir=settings.models_path,
        n_threads=settings.WHISPER_THREADS,
        verbose=verbose,
    )
