from typing import Protocol

from .config import Settings
from .errors import LLMError, ProviderKeyMissingError

SYSTEM_PROMPT = (
    "You are a helpful, concise AI assistant. "
    "Respond clearly in 3-4 plain-text sentences without markdown."
)


class LLMEngine(Protocol):
    @property
    def provider_name(self) -> str: ...

    def generate_reply(self, transcript: str) -> str: ...


class MockLLMEngine:
    @property
    def provider_name(self) -> str:
        return "mock"

    def generate_reply(self, transcript: str) -> str:
        return f"You said: {transcript}"


class GroqLLMEngine:
    def __init__(
        self,
        api_key: str,
        # Groq model options (set GROQ_MODEL in .env):
        # - openai/gpt-oss-120b (default): larger model
        # - openai/gpt-oss-20b: faster and cheaper
        # - qwen/qwen3.8-27b: preview model, may be changed or removed by Groq
        model: str = "openai/gpt-oss-120b",
        timeout_seconds: int = 30,
    ):
        self._api_key = api_key.strip()
        self.model = model
        self.timeout_seconds = timeout_seconds

    @property
    def provider_name(self) -> str:
        return "groq"

    def generate_reply(self, transcript: str) -> str:
        # Imported here so runs without Groq start faster
        import groq
        from langchain_groq import ChatGroq

        try:
            llm = ChatGroq(
                model=self.model,
                api_key=self._api_key,
                temperature=0.7,
                max_tokens=1024,
                timeout=self.timeout_seconds,
                max_retries=2,
            )
            reply = llm.invoke([("system", SYSTEM_PROMPT), ("human", transcript.strip())])
            content = reply.text.strip()
        except groq.AuthenticationError as e:
            raise LLMError("Groq authentication failed. Check GROQ_API_KEY in .env.") from e
        except groq.APIStatusError as e:
            raise LLMError(f"Groq API request failed with HTTP status {e.status_code}.") from e
        except groq.APIConnectionError as e:
            raise LLMError(f"Could not reach Groq API: {e}") from e
        except Exception as e:
            raise LLMError(f"Groq reply failed: {e}") from e

        if not content:
            raise LLMError("Groq API returned an empty reply.")
        return content


def create_llm_engine(settings: Settings) -> LLMEngine:
    provider = settings.LLM_PROVIDER.lower()
    api_key = settings.GROQ_API_KEY.strip()

    if provider == "mock":
        return MockLLMEngine()

    if provider == "groq":
        if not api_key:
            raise ProviderKeyMissingError(
                "LLM_PROVIDER is set to 'groq', but GROQ_API_KEY is missing. "
                "Add GROQ_API_KEY to backend/.env or use --llm mock."
            )
        return GroqLLMEngine(
            api_key=api_key,
            model=settings.GROQ_MODEL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        )

    # provider == "auto": use Groq when a key is configured, otherwise fall back to mock
    if api_key:
        return GroqLLMEngine(
            api_key=api_key,
            model=settings.GROQ_MODEL,
            timeout_seconds=settings.LLM_TIMEOUT_SECONDS,
        )
    return MockLLMEngine()
