from pathlib import Path
from unittest.mock import patch

import pytest

from src.audio import prepare_audio
from src.errors import (
    AudioFormatError,
    AudioMissingError,
    AudioTooLargeError,
    AudioTooLongError,
    FFmpegNotFoundError,
)


def test_valid_wav_fast_path(valid_wav: Path):
    with prepare_audio(valid_wav) as info:
        assert info.converted is False
        assert info.sample_rate == 16000
        assert info.channels == 1
        assert info.sample_width == 2
        assert 1.4 < info.duration_seconds < 1.6
        assert info.wav_path == valid_wav


def test_missing_file_raises_error(tmp_path: Path):
    missing = tmp_path / "does_not_exist.wav"
    with pytest.raises(AudioMissingError) as exc_info, prepare_audio(missing):
        pass
    assert exc_info.value.code == "AUDIO_NOT_FOUND"


def test_unsupported_extension_raises_error(tmp_path: Path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello")
    with pytest.raises(AudioFormatError) as exc_info, prepare_audio(txt_file):
        pass
    assert exc_info.value.code == "AUDIO_FORMAT_UNSUPPORTED"


def test_empty_file_raises_error(tmp_path: Path):
    empty_file = tmp_path / "empty.wav"
    empty_file.touch()
    with pytest.raises(AudioFormatError) as exc_info, prepare_audio(empty_file):
        pass
    assert exc_info.value.code == "AUDIO_FORMAT_UNSUPPORTED"


def test_file_too_large_raises_error(valid_wav: Path):
    with pytest.raises(AudioTooLargeError) as exc_info, prepare_audio(valid_wav, max_size_mb=0):
        pass
    assert exc_info.value.code == "AUDIO_TOO_LARGE"


def test_file_too_long_raises_error(too_long_wav: Path):
    with pytest.raises(AudioTooLongError) as exc_info, prepare_audio(too_long_wav, max_seconds=30):
        pass
    assert exc_info.value.code == "AUDIO_TOO_LONG"


def test_ffmpeg_missing_raises_error(stereo_wav: Path):
    with patch("shutil.which", return_value=None):
        with pytest.raises(FFmpegNotFoundError) as exc_info, prepare_audio(stereo_wav):
            pass
        assert exc_info.value.code == "FFMPEG_NOT_FOUND"


def test_ffmpeg_conversion_and_cleanup(stereo_wav: Path):
    import shutil
    from subprocess import CompletedProcess

    def fake_ffmpeg(cmd, **kwargs):
        # Write a valid 16 kHz mono WAV to the temp output path (last CLI argument)
        out_path = Path(cmd[-1])
        import wave

        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00" * (16000 * 2))
        return CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")

    temp_path_captured = None
    with (
        patch.object(shutil, "which", return_value="/usr/bin/ffmpeg"),
        patch("subprocess.run", side_effect=fake_ffmpeg) as mock_run,
    ):
        with prepare_audio(stereo_wav) as info:
            assert info.converted is True
            assert info.sample_rate == 16000
            assert info.channels == 1
            assert info.wav_path.exists()
            temp_path_captured = info.wav_path
        mock_run.assert_called_once()

    assert temp_path_captured is not None
    assert not temp_path_captured.exists()


def test_ffmpeg_cleanup_on_downstream_error(stereo_wav: Path):
    from subprocess import CompletedProcess

    def fake_ffmpeg(cmd, **kwargs):
        out_path = Path(cmd[-1])
        import wave

        with wave.open(str(out_path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(b"\x00" * (16000 * 2))
        return CompletedProcess(args=cmd, returncode=0, stdout=b"", stderr=b"")

    temp_path_captured = None
    with (
        patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("subprocess.run", side_effect=fake_ffmpeg),
        pytest.raises(RuntimeError, match="boom"),
        prepare_audio(stereo_wav) as info,
    ):
        temp_path_captured = info.wav_path
        assert temp_path_captured.exists()
        raise RuntimeError("boom")

    assert temp_path_captured is not None
    assert not temp_path_captured.exists()


def test_ffmpeg_failure_raises_format_error(stereo_wav: Path):
    from subprocess import CompletedProcess

    failed = CompletedProcess(args=["ffmpeg"], returncode=1, stdout=b"", stderr=b"invalid data")
    with (
        patch("shutil.which", return_value="/usr/bin/ffmpeg"),
        patch("subprocess.run", return_value=failed),
        pytest.raises(AudioFormatError) as exc_info,
        prepare_audio(stereo_wav),
    ):
        pass
    assert exc_info.value.code == "AUDIO_FORMAT_UNSUPPORTED"
