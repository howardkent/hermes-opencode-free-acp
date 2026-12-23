"""OpenCode Free ACP, using only Hermes's documented provider interface."""
from providers import register_provider
from providers.base import ProviderProfile
from typing import Any

from .constants import DEFAULT_MODEL, FREE_MODELS, VERSION, opencode_command


class OpenCodeFreeProfile(ProviderProfile):
    def create_client(self, **client_kwargs):
        from .acp_client import OpenCodeFreeClient

        if not client_kwargs.get("command") and not client_kwargs.get("acp_command"):
            client_kwargs["command"] = opencode_command()
        if not client_kwargs.get("args") and not client_kwargs.get("acp_args"):
            client_kwargs["args"] = ["acp"]
        return OpenCodeFreeClient(**client_kwargs)

    def fetch_models(self, *, api_key=None, base_url=None, timeout=15.0):
        client = self.create_client()
        try:
            offered = set(client.list_models(timeout_seconds=timeout))
            return [model for model in FREE_MODELS if model in offered]
        except (OSError, RuntimeError, TimeoutError, ValueError):
            return None
        finally:
            client.close()

    def get_model_context_length(self, model):
        return 131072 if model in FREE_MODELS else None

def _classify_opencode_free_error(
    error: Exception,
    *,
    status_code: int | None = None,
    error_code: str | None = None,
    message: str = "",
    body: Any = None,
    model: str | None = None,
) -> dict[str, Any] | None:
    """Classify ACP transport errors so the configured fallback chain runs.

    OpenCode ACP internal errors (JSON-RPC code -32603) are transport-level
    failures that occur before any LLM inference.  They are retryable and
    should trigger provider fallback, not terminate the turn.
    """
    text = f"{error} {message}".lower()
    # Free usage limit / rate limit (ACP server returns -32603 with 429 status).
    if "free-limit" in text or "free usage limit" in text or "status=429" in text or "status = 429" in text:
        # Extract retryAfterMs from the error message if present.
        import re, time
        retry_after_ms = None
        m = re.search(r"retryafterms=(\d+)", text)
        if m:
            try:
                retry_after_ms = int(m.group(1))
            except ValueError:
                retry_after_ms = None
        error_context = {"allowance_scope": "acp_free_usage"}
        if retry_after_ms is not None and retry_after_ms > 0:
            error_context["reset_at"] = time.time() + retry_after_ms / 1000.0
            error_context["retry_after_ms"] = retry_after_ms
        return {
            "reason": "rate_limit",
            "retryable": False,
            "should_fallback": True,
            "should_compress": False,
            "should_rotate_credential": False,
            "error_context": error_context,
        }
    # JSON-RPC internal error code from the ACP transport.
    if "-32603" in text:
        return {
            "reason": "server_error",
            "retryable": True,
            "should_fallback": True,
            "should_compress": False,
            "should_rotate_credential": False,
        }
    # Any OpenCode ACP transport failure (session/new, session/prompt, etc.)
    if "opencode acp" in text and "failed" in text:
        return {
            "reason": "server_error",
            "retryable": True,
            "should_fallback": True,
            "should_compress": False,
            "should_rotate_credential": False,
        }
    # ACP process launch / transport failures.
    if "could not launch/contain opencode acp" in text or "opencode acp exited before replying" in text:
        return {
            "reason": "timeout",
            "retryable": True,
            "should_fallback": True,
            "should_compress": False,
            "should_rotate_credential": False,
        }
    return None


profile = OpenCodeFreeProfile(
    classify_api_error=_classify_opencode_free_error,
    name="opencode-free-acp",
    display_name="OpenCode Free (ACP)",
    description=f"Real OpenCode CLI, Hermes-owned tools, curated free models (bridge {VERSION})",
    auth_type="external_process",
    api_mode="chat_completions",
    base_url="acp://opencode-free",
    process_command=opencode_command(),
    process_args=("acp",),
    process_command_env_vars=("HERMES_OPENCODE_ACP_COMMAND",),
    supports_health_check=False,
    fallback_models=FREE_MODELS,
    default_aux_model=DEFAULT_MODEL,
    model_capabilities={model: {
        "context_window": 131072,
        "supports_tools": True,
        "supports_vision": False,
        "supports_reasoning": False,
    } for model in FREE_MODELS},
)
register_provider(profile)
