import json
from pathlib import Path
from unittest.mock import patch

from src.errors import LLMError

try:
    from main import main
except ImportError:
    from backend.main import main


def test_cli_mock_success(valid_wav: Path, capsys):
    exit_code = main([str(valid_wav), "--engine", "mock", "--llm", "mock"])
    assert exit_code == 0
    captured = capsys.readouterr()
    assert "STT Model:       mock-whisper (CPU)" in captured.out
    assert 'Transcript:      "what time do you open on saturday"' in captured.out
    assert "LLM Provider:    mock" in captured.out
    assert 'LLM Response:    "You said: what time do you open on saturday"' in captured.out


def test_cli_mock_json_output(valid_wav: Path, capsys):
    exit_code = main([str(valid_wav), "--engine", "mock", "--llm", "mock", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["transcript"] == "what time do you open on saturday"
    assert data["llm_response"] == "You said: what time do you open on saturday"
    assert data["llm_provider"] == "mock"
    assert data["stt_model"] == "mock-whisper"
    assert data["audio_file"] == valid_wav.name
    assert data["audio_duration_seconds"] == 1.5
    assert data["audio_converted"] is False


def test_cli_groq_missing_key_error(valid_wav: Path, capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    exit_code = main([str(valid_wav), "--engine", "mock", "--llm", "groq", "--json"])
    assert exit_code == 1
    captured = capsys.readouterr()
    data = json.loads(captured.err)
    assert data["error"]["code"] == "PROVIDER_KEY_MISSING"


def test_cli_missing_file_error(tmp_path: Path, capsys):
    missing_file = tmp_path / "not_there.wav"
    exit_code = main([str(missing_file), "--engine", "mock", "--llm", "mock"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "[AUDIO_NOT_FOUND]" in captured.err


def test_cli_missing_file_json_error(tmp_path: Path, capsys):
    missing_file = tmp_path / "not_there.wav"
    exit_code = main([str(missing_file), "--engine", "mock", "--llm", "mock", "--json"])
    assert exit_code == 1
    captured = capsys.readouterr()
    data = json.loads(captured.err)
    assert data["error"]["code"] == "AUDIO_NOT_FOUND"


def test_cli_too_long_audio_error(too_long_wav: Path, capsys):
    exit_code = main([str(too_long_wav), "--engine", "mock", "--llm", "mock"])
    assert exit_code == 1
    captured = capsys.readouterr()
    assert "[AUDIO_TOO_LONG]" in captured.err


def test_cli_groq_failure_keeps_transcript(valid_wav: Path, capsys, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    args = [str(valid_wav), "--engine", "mock", "--llm", "groq"]
    with patch("src.llm.GroqLLMEngine.generate_reply", side_effect=LLMError("offline")):
        assert main([*args, "--json"]) == 2
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["transcript"] == "what time do you open on saturday"
        assert data["llm_response"] is None
        assert json.loads(captured.err)["error"]["code"] == "LLM_FAILED"

        assert main(args) == 2
        captured = capsys.readouterr()
        assert "what time do you open on saturday" in captured.out
        assert "[LLM_FAILED]" in captured.err


def test_cli_invalid_settings_are_reported(valid_wav: Path, capsys, monkeypatch):
    monkeypatch.setenv("MAX_AUDIO_SECONDS", "0")
    monkeypatch.setenv("WHISPER_THREADS", "secret-value")
    assert main([str(valid_wav), "--engine", "mock", "--llm", "mock", "--json"]) == 1
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "CONFIG_INVALID"
    assert "MAX_AUDIO_SECONDS" in error["message"]
    assert "WHISPER_THREADS" in error["message"]
    assert "secret-value" not in error["message"]
