from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.audio import AudioInfo, prepare_audio
from src.config import Settings
from src.errors import EmptyTranscriptError, ModelNotReadyError
from src.stt import (
    MockSTTEngine,
    WhisperSTTEngine,
    clean_transcript,
    create_stt_engine,
    is_model_file_valid,
)


def test_mock_engine_success(valid_wav: Path):
    engine = MockSTTEngine(mock_transcript="Testing whisper mock.")
    audio_info = AudioInfo(
        original_path=valid_wav,
        wav_path=valid_wav,
        size_bytes=1000,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        duration_seconds=1.5,
        converted=False,
    )
    result = engine.transcribe(audio_info)
    assert result.transcript == "Testing whisper mock."
    assert result.model_name == "mock-whisper"
    assert result.audio_duration_seconds == 1.5
    assert result.processing_time_ms > 0


def test_mock_engine_empty_transcript_raises_error(valid_wav: Path):
    engine = MockSTTEngine(mock_transcript="")
    audio_info = AudioInfo(
        original_path=valid_wav,
        wav_path=valid_wav,
        size_bytes=1000,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        duration_seconds=1.5,
        converted=False,
    )
    with pytest.raises(EmptyTranscriptError) as exc_info:
        engine.transcribe(audio_info)
    assert exc_info.value.code == "NO_SPEECH_DETECTED"


def test_whisper_engine_missing_weights_raises_error(valid_wav: Path, tmp_path: Path):
    engine = WhisperSTTEngine(model_id="base.en", models_dir=tmp_path)
    audio_info = AudioInfo(
        original_path=valid_wav,
        wav_path=valid_wav,
        size_bytes=1000,
        sample_rate=16000,
        channels=1,
        sample_width=2,
        duration_seconds=1.5,
        converted=False,
    )
    with pytest.raises(ModelNotReadyError) as exc_info:
        engine.transcribe(audio_info)
    assert exc_info.value.code == "MODEL_NOT_READY"


def test_create_stt_engine_factory():
    mock_settings = Settings(STT_ENGINE="mock")
    engine = create_stt_engine(mock_settings)
    assert isinstance(engine, MockSTTEngine)

    whisper_settings = Settings(STT_ENGINE="whisper")
    engine_whisper = create_stt_engine(whisper_settings)
    assert isinstance(engine_whisper, WhisperSTTEngine)


@pytest.mark.parametrize(
    "text", ["", " [BLANK_AUDIO]", "[BLANK_AUDIO] [BLANK_AUDIO]", "(music)", "..."]
)
def test_clean_transcript_without_speech_is_empty(text: str):
    assert clean_transcript(text) == ""


def test_clean_transcript_keeps_speech():
    assert clean_transcript(" Hello   there. [BLANK_AUDIO]") == "Hello there."
    assert clean_transcript("Call me (maybe) today") == "Call me (maybe) today"


def test_whisper_engine_silence_raises_no_speech(valid_wav: Path, tmp_path: Path):
    engine = WhisperSTTEngine(models_dir=tmp_path)
    engine._model = MagicMock()
    engine._model.transcribe.return_value = [MagicMock(text="[BLANK_AUDIO]")]
    with prepare_audio(valid_wav) as audio_info, pytest.raises(EmptyTranscriptError):
        engine.transcribe(audio_info)


def test_whisper_engine_cut_off_model_raises_error(valid_wav: Path, tmp_path: Path):
    weights = tmp_path / "ggml-base.en.bin"
    weights.write_bytes(b"lmgg" + b"\x00" * 100)
    assert is_model_file_valid(weights, "base.en") is False
    engine = WhisperSTTEngine(models_dir=tmp_path)
    with prepare_audio(valid_wav) as audio_info, pytest.raises(ModelNotReadyError) as exc_info:
        engine.transcribe(audio_info)
    assert "incomplete" in exc_info.value.message


def test_whisper_engine_runs_on_cpu_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # On some Macs whisper.cpp picks the GPU by default and returns wrong text.
    model_class = MagicMock()
    monkeypatch.setattr("pywhispercpp.model.Model", model_class)
    monkeypatch.setattr("src.stt.is_model_file_valid", lambda path, model_id: True)
    (tmp_path / "ggml-base.en.bin").touch()
    WhisperSTTEngine(models_dir=tmp_path)._get_model()
    assert model_class.call_args.kwargs["context_params"] == {"use_gpu": False}
