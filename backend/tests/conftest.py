import sys
import wave
from pathlib import Path

import pytest

# Ensure both backend/ and the repository root are in sys.path
backend_dir = Path(__file__).resolve().parent.parent
repo_dir = backend_dir.parent

for p in (backend_dir, repo_dir):
    p_str = str(p)
    if p_str not in sys.path:
        sys.path.insert(0, p_str)


def _create_wav(
    path: Path,
    framerate: int = 16000,
    channels: int = 1,
    sampwidth: int = 2,
    duration_sec: float = 1.0,
) -> Path:
    n_frames = int(framerate * duration_sec)
    # Generate 16-bit PCM silence/dummy samples (2 bytes per sample per channel)
    raw_data = b"\x00" * (n_frames * channels * sampwidth)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sampwidth)
        w.setframerate(framerate)
        w.writeframes(raw_data)
    return path


@pytest.fixture
def valid_wav(tmp_path: Path) -> Path:
    return _create_wav(
        tmp_path / "valid_16k_mono.wav", framerate=16000, channels=1, duration_sec=1.5
    )


@pytest.fixture
def stereo_wav(tmp_path: Path) -> Path:
    return _create_wav(tmp_path / "stereo.wav", framerate=16000, channels=2, duration_sec=1.0)


@pytest.fixture
def high_sr_wav(tmp_path: Path) -> Path:
    return _create_wav(tmp_path / "44k.wav", framerate=44100, channels=1, duration_sec=1.0)


@pytest.fixture
def too_long_wav(tmp_path: Path) -> Path:
    return _create_wav(tmp_path / "too_long.wav", framerate=16000, channels=1, duration_sec=35.0)


@pytest.fixture
def corrupt_file(tmp_path: Path) -> Path:
    p = tmp_path / "corrupt.wav"
    p.write_bytes(b"NOT_A_VALID_WAV_HEADER_DATA")
    return p
