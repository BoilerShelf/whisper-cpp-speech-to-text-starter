import argparse
import json
import sys
from pathlib import Path

from src.audio import prepare_audio
from src.config import load_settings
from src.errors import (
    AppError,
    AudioFormatError,
    AudioMissingError,
    AudioTooLargeError,
    AudioTooLongError,
    ConfigError,
    EmptyTranscriptError,
    FFmpegNotFoundError,
    LLMError,
    ModelNotReadyError,
    ProviderKeyMissingError,
)
from src.llm import create_llm_engine
from src.stt import create_stt_engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python-whisper-starter",
        description="Local Speech-to-Text in Python using whisper.cpp on CPU. No API key required.",
    )
    parser.add_argument(
        "audio_path",
        help="Path to the audio file (WAV, MP3, M4A, OGG, WEBM, FLAC, MP4).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output structured JSON instead of human-readable text.",
    )
    parser.add_argument(
        "--engine",
        choices=["whisper", "mock"],
        default=None,
        help="Override STT engine ('whisper' or 'mock').",
    )
    parser.add_argument(
        "--llm",
        choices=["auto", "mock", "groq"],
        default=None,
        help="Override LLM reply provider ('auto', 'mock', or 'groq').",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show underlying whisper.cpp C++ logs.",
    )
    return parser


def print_error(code: str, message: str, as_json: bool) -> None:
    if as_json:
        error = {"error": {"code": code, "message": message}}
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr)
    else:
        print(f"Error [{code}]: {message}", file=sys.stderr)


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    audio_path = Path(args.audio_path)

    try:
        settings = load_settings()
        if args.engine:
            settings.STT_ENGINE = args.engine
        if args.llm:
            settings.LLM_PROVIDER = args.llm

        engine = create_stt_engine(settings, verbose=args.verbose)
        llm_engine = create_llm_engine(settings)
        with prepare_audio(
            audio_path,
            max_size_mb=settings.MAX_AUDIO_SIZE_MB,
            max_seconds=settings.MAX_AUDIO_SECONDS,
        ) as audio_info:
            result = engine.transcribe(audio_info)

        llm_provider = llm_engine.provider_name
        llm_response = None
        llm_error = None
        try:
            llm_response = llm_engine.generate_reply(result.transcript)
        except LLMError as e:
            # Keep the finished transcript even when the reply fails
            llm_error = e

        if args.json:
            output = {
                "transcript": result.transcript,
                "llm_response": llm_response,
                "llm_provider": llm_provider,
                "stt_model": result.model_name,
                "audio_file": audio_path.name,
                "audio_duration_seconds": result.audio_duration_seconds,
                "processing_time_ms": result.processing_time_ms,
                "audio_converted": audio_info.converted,
            }
            print(json.dumps(output, indent=2, ensure_ascii=False))
        else:
            conv_note = " (auto-converted to 16kHz mono)" if audio_info.converted else ""
            print(
                f"Audio:           {audio_path.name}{conv_note} ({result.audio_duration_seconds}s)"
            )
            print(f"STT Model:       {result.model_name} (CPU)")
            print(f"Time:            {result.processing_time_ms} ms (transcription)")
            print(f'Transcript:      "{result.transcript}"')
            print(f"LLM Provider:    {llm_provider}")
            if llm_error is None:
                print(f'LLM Response:    "{llm_response}"')

        if llm_error is not None:
            print_error(llm_error.code, llm_error.message, args.json)
            return 2
        return 0

    except (
        ConfigError,
        AudioMissingError,
        AudioFormatError,
        AudioTooLargeError,
        AudioTooLongError,
        FFmpegNotFoundError,
        EmptyTranscriptError,
        ProviderKeyMissingError,
    ) as e:
        print_error(e.code, e.message, args.json)
        return 1

    except (ModelNotReadyError, AppError) as e:
        print_error(e.code, e.message, args.json)
        return 2

    except Exception as e:  # noqa: BLE001
        print_error("INTERNAL_ERROR", str(e), args.json)
        return 2


if __name__ == "__main__":
    sys.exit(main())
