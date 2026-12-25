import contextlib
import shutil
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .errors import (
    AudioFormatError,
    AudioMissingError,
    AudioTooLargeError,
    AudioTooLongError,
    FFmpegNotFoundError,
)

SUPPORTED_EXTENSIONS = {".wav", ".m4a", ".ogg", ".mp3", ".webm", ".flac", ".mp4"}


@dataclass
class AudioInfo:
    original_path: Path
    wav_path: Path
    size_bytes: int
    sample_rate: int
    channels: int
    sample_width: int
    duration_seconds: float
    converted: bool


@contextlib.contextmanager
def prepare_audio(
    file_path: Path | str,
    max_size_mb: int = 10,
    max_seconds: int = 30,
) -> Iterator[AudioInfo]:
    path = Path(file_path).resolve()

    if not path.is_file():
        raise AudioMissingError(f"Audio file '{path}' was not found.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise AudioFormatError(f"Unsupported format '{ext}'. Supported: {supported}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise AudioFormatError("Audio file is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if size_bytes > max_bytes:
        size_mb = size_bytes / (1024 * 1024)
        raise AudioTooLargeError(f"File size ({size_mb:.1f} MB) exceeds limit of {max_size_mb} MB.")

    # Fast path: check if file is already a compliant 16kHz mono 16-bit WAV
    if ext == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                channels = w.getnchannels()
                sample_width = w.getsampwidth()
                rate = w.getframerate()
                frames = w.getnframes()
                duration = frames / rate if rate > 0 else 0.0

            if channels == 1 and sample_width == 2 and rate == 16000:
                if duration <= 0:
                    raise AudioFormatError("Audio file duration is zero.")
                if duration > max_seconds:
                    raise AudioTooLongError(
                        f"Audio duration ({duration:.1f}s) exceeds limit of {max_seconds}s."
                    )

                yield AudioInfo(
                    original_path=path,
                    wav_path=path,
                    size_bytes=size_bytes,
                    sample_rate=16000,
                    channels=1,
                    sample_width=2,
                    duration_seconds=duration,
                    converted=False,
                )
                return
        except wave.Error:
            # If wave module fails to parse, fallback to ffmpeg conversion
            pass

    # Conversion path: requires ffmpeg
    if not shutil.which("ffmpeg"):
        raise FFmpegNotFoundError(
            f"ffmpeg is required to process '{ext}' or non-16kHz WAV files, but was not found. "
            "Please install ffmpeg or provide a 16kHz mono 16-bit PCM WAV."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_wav_path = Path(temp_file.name)

    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(temp_wav_path),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        except subprocess.TimeoutExpired as e:
            raise AudioFormatError("Audio conversion timed out after 60 seconds.") from e

        if res.returncode != 0:
            err_msg = res.stderr.decode("utf-8", errors="replace").strip()
            raise AudioFormatError(f"Failed to convert audio via ffmpeg: {err_msg[:200]}")

        try:
            with wave.open(str(temp_wav_path), "rb") as w:
                rate = w.getframerate()
                frames = w.getnframes()
                duration = frames / rate if rate > 0 else 0.0
        except wave.Error as e:
            raise AudioFormatError(
                "Converted audio is not a valid WAV file (input may lack an audio stream)."
            ) from e

        if duration <= 0:
            raise AudioFormatError("Converted audio has zero length.")
        if duration > max_seconds:
            raise AudioTooLongError(
                f"Audio duration ({duration:.1f}s) exceeds limit of {max_seconds}s."
            )

        yield AudioInfo(
            original_path=path,
            wav_path=temp_wav_path,
            size_bytes=size_bytes,
            sample_rate=16000,
            channels=1,
            sample_width=2,
            duration_seconds=duration,
            converted=True,
        )
    finally:
        if temp_wav_path.exists():
            temp_wav_path.unlink(missing_ok=True)
