from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import download_model as script

VALID = b"lmgg" + b"\x00" * 100


@pytest.fixture
def target(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("WHISPER_MODEL", "tiny.en")
    return tmp_path / "ggml-tiny.en.bin"


def _fetch(content: bytes, error: BaseException | None = None):
    def fetch(model_id, download_dir):
        path = Path(download_dir) / f"ggml-{model_id}.bin"
        path.write_bytes(content)
        if error:
            raise error
        return str(path)

    return patch("pywhispercpp.utils.download_model", side_effect=fetch)


def test_download_saves_model(target: Path):
    with _fetch(VALID):
        assert script.download_model() == 0
    assert target.read_bytes() == VALID
    assert list(target.parent.iterdir()) == [target]


def test_interrupted_download_leaves_nothing_behind(target: Path):
    with _fetch(VALID, KeyboardInterrupt()):
        assert script.download_model() == 130
    assert list(target.parent.iterdir()) == []


def test_invalid_download_is_rejected(target: Path):
    with _fetch(b"<html>Not found</html>"):
        assert script.download_model() == 1
    assert not target.exists()


def test_invalid_existing_model_is_replaced(target: Path):
    target.write_bytes(b"broken")
    with _fetch(VALID):
        assert script.download_model() == 0
    assert target.read_bytes() == VALID


def test_valid_existing_model_is_kept(target: Path):
    target.write_bytes(VALID)
    with _fetch(b"") as fetch:
        assert script.download_model() == 0
    fetch.assert_not_called()


def test_invalid_setting_stops_download(target: Path, capsys, monkeypatch):
    monkeypatch.setenv("WHISPER_THREADS", "0")
    with _fetch(VALID) as fetch:
        assert script.download_model() == 1
    fetch.assert_not_called()
    assert "[CONFIG_INVALID]" in capsys.readouterr().err
