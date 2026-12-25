class AppError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


class ConfigError(AppError):
    def __init__(self, message: str = "Invalid configuration."):
        super().__init__("CONFIG_INVALID", message)


class AudioMissingError(AppError):
    def __init__(self, message: str = "Audio file not found."):
        super().__init__("AUDIO_NOT_FOUND", message)


class AudioFormatError(AppError):
    def __init__(self, message: str = "Unsupported or invalid audio format."):
        super().__init__("AUDIO_FORMAT_UNSUPPORTED", message)


class AudioTooLargeError(AppError):
    def __init__(self, message: str = "Audio file size exceeds configured limit."):
        super().__init__("AUDIO_TOO_LARGE", message)


class AudioTooLongError(AppError):
    def __init__(self, message: str = "Audio duration exceeds configured limit."):
        super().__init__("AUDIO_TOO_LONG", message)


class FFmpegNotFoundError(AppError):
    def __init__(
        self,
        message: str = "ffmpeg is required to convert this audio file, but was not found.",
    ):
        super().__init__("FFMPEG_NOT_FOUND", message)


class ModelNotReadyError(AppError):
    def __init__(self, message: str = "Model weights are not downloaded or not ready."):
        super().__init__("MODEL_NOT_READY", message)


class EmptyTranscriptError(AppError):
    def __init__(self, message: str = "No speech detected in audio."):
        super().__init__("NO_SPEECH_DETECTED", message)


class TranscriptionError(AppError):
    def __init__(self, message: str = "Audio transcription failed."):
        super().__init__("STT_FAILED", message)


class ProviderKeyMissingError(AppError):
    def __init__(self, message: str = "GROQ_API_KEY is required when LLM_PROVIDER is 'groq'."):
        super().__init__("PROVIDER_KEY_MISSING", message)


class LLMError(AppError):
    def __init__(self, message: str = "LLM reply generation failed."):
        super().__init__("LLM_FAILED", message)
