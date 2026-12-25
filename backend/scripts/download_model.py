import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings
from src.errors import ConfigError
from src.stt import is_model_file_valid


def download_model() -> int:
    try:
        settings = load_settings()
    except ConfigError as e:
        print(f"Error [{e.code}]: {e.message}", file=sys.stderr)
        return 1

    models_dir = settings.models_path
    models_dir.mkdir(parents=True, exist_ok=True)
    model_id = settings.WHISPER_MODEL
    target_file = models_dir / f"ggml-{model_id}.bin"

    print(f"Target model:     {model_id}")
    print(f"Target directory: {models_dir}")

    if target_file.exists():
        if is_model_file_valid(target_file, model_id):
            size_mb = target_file.stat().st_size / (1024 * 1024)
            print(f"Model already downloaded: {target_file} ({size_mb:.1f} MB)")
            return 0
        print("Existing model file is incomplete or invalid. Downloading it again.")

    print(f"Downloading '{model_id}' weights...")
    start = time.perf_counter()

    from pywhispercpp.utils import download_model as fetch_weights

    # Download to a temporary folder first, so an interrupted download never looks complete
    try:
        with tempfile.TemporaryDirectory(prefix=".download-", dir=models_dir) as temp_dir:
            downloaded = fetch_weights(model_id, download_dir=temp_dir)
            if downloaded is None:
                print(f"Error: unknown model '{model_id}'. Check WHISPER_MODEL.", file=sys.stderr)
                return 1
            if not is_model_file_valid(Path(downloaded), model_id):
                print(
                    "Error: downloaded file is incomplete or invalid. Try again.", file=sys.stderr
                )
                return 1
            Path(downloaded).replace(target_file)
    except KeyboardInterrupt:
        print("\nDownload cancelled. Run this script again to restart it.", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001
        print(f"Error: download failed: {e}", file=sys.stderr)
        return 1

    size_mb = target_file.stat().st_size / (1024 * 1024)
    print(f"Downloaded: {target_file}")
    print(f"File size:  {size_mb:.1f} MB")
    print(f"Time taken: {time.perf_counter() - start:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(download_model())
