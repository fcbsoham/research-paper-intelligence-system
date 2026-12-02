"""Configurable LLM backends: Hugging Face Inference (default, free token) or local transformers."""

from __future__ import annotations

from typing import Protocol

from rpis.config import Settings
from rpis.logging_setup import get_logger

logger = get_logger("llm")

Message = dict[str, str]  # {"role": "system"|"user"|"assistant", "content": str}


class LLMError(RuntimeError):
    """Generation failed (network, rate limit, model unavailable, ...)."""


class MissingCredentialsError(LLMError):
    """No Hugging Face token is configured for a backend that needs one."""


class LLMClient(Protocol):
    model_name: str

    def generate(self, messages: list[Message]) -> str: ...


class HFInferenceClient:
    """Chat completion through Hugging Face Inference Providers (needs HF_TOKEN)."""

    def __init__(
        self, model: str, token: str | None, max_new_tokens: int = 512, temperature: float = 0.1, timeout: float = 90.0
    ) -> None:
        if not token:
            raise MissingCredentialsError(
                "HF_TOKEN is not set. Create a free token at https://huggingface.co/settings/tokens "
                "and put it in your .env file (see .env.example), or set RPIS_LLM_PROVIDER=hf_local."
            )
        self.model_name = model
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        try:
            from huggingface_hub import InferenceClient
        except ImportError as exc:
            raise LLMError("huggingface_hub is not installed. Run: pip install -r requirements.txt") from exc
        self._client = InferenceClient(model=model, token=token, timeout=timeout)

    def generate(self, messages: list[Message]) -> str:
        try:
            out = self._client.chat_completion(
                messages=messages, max_tokens=self.max_new_tokens, temperature=max(self.temperature, 0.01)
            )
            text = out.choices[0].message.content or ""
        except Exception as exc:
            msg = str(exc)
            hint = ""
            if any(code in msg for code in ("401", "403")):
                hint = " Check that HF_TOKEN is valid and the model is accessible to your account."
            elif "429" in msg:
                hint = " Free-tier rate limit reached; wait a bit or use a smaller model."
            elif "404" in msg or "not supported" in msg.lower():
                hint = f" Model '{self.model_name}' may be unavailable on free inference; set RPIS_LLM_MODEL."
            logger.error("llm call failed", extra={"model": self.model_name}, exc_info=True)
            raise LLMError(f"LLM request failed: {msg[:300]}.{hint}") from exc
        return text.strip()


class HFLocalClient:
    """Runs a small instruction-tuned model locally on CPU via transformers (lazy load)."""

    def __init__(self, model: str, max_new_tokens: int = 512, temperature: float = 0.1) -> None:
        self.model_name = model
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            try:
                from transformers import pipeline

                self._pipe = pipeline("text-generation", model=self.model_name, device=-1)
            except ImportError as exc:
                raise LLMError(
                    "transformers/torch not installed for hf_local. Run: pip install transformers torch"
                ) from exc
            except Exception as exc:
                raise LLMError(f"Could not load local model '{self.model_name}': {exc}") from exc
        return self._pipe

    def generate(self, messages: list[Message]) -> str:
        pipe = self._load()
        try:
            kwargs = (
                {"do_sample": True, "temperature": self.temperature} if self.temperature > 0 else {"do_sample": False}
            )
            out = pipe(messages, max_new_tokens=self.max_new_tokens, **kwargs)
            return out[0]["generated_text"][-1]["content"].strip()
        except Exception as exc:
            raise LLMError(f"Local generation failed: {exc}") from exc


def create_llm(settings: Settings) -> LLMClient:
    """Build the configured backend. Raises MissingCredentialsError / LLMError with actionable messages."""
    if settings.llm_provider == "hf_local":
        return HFLocalClient(settings.llm_model, settings.max_new_tokens, settings.temperature)
    return HFInferenceClient(settings.llm_model, settings.hf_token, settings.max_new_tokens, settings.temperature)
