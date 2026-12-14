"""Speech-to-text backend for the ``transcribe-audio`` plugin tool.

The plugin reads its own top-level ``transcribe`` section from ``config.yaml``,
independent of the built-in ``stt`` section used by Hermes voice mode.  The
schema mirrors ``stt`` (``enabled``, ``provider``, ``language``, ``prompt`` and
per-provider sections), so the same provider/model/language settings work.

The remote provider request shapes are copied from Hermes' voice-mode
implementation (OpenAI-compatible, OpenRouter, Groq, Mistral, xAI, ElevenLabs,
Gemini, DeepInfra).  Local Whisper and command providers are not implemented
here; the plugin is for remote STT.

The module is import-light: optional Hermes imports happen inside functions so
a missing dependency never breaks plugin loading.
"""

from __future__ import annotations

import base64
import importlib
import json
import logging
import mimetypes
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Formats Hermes' voice mode accepts. Kept in sync with
# ``speech.transcription.settings.SUPPORTED_FORMATS`` but copied so the plugin
# does not depend on that module.
SUPPORTED_FORMATS = {
    ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm", ".ogg",
    ".oga", ".opus", ".aac", ".flac", ".caf", ".aiff", ".aif", ".silk",
}
MAX_FILE_SIZE = 25 * 1024 * 1024  # 25 MB, the common remote upload cap
DEFAULT_TIMEOUT = 60.0

DEFAULT_MODELS = {
    "openai": "whisper-1",
    "openrouter": "openai/whisper-large-v3-turbo",
    "groq": "whisper-large-v3-turbo",
    "mistral": "voxtral-mini-latest",
    "xai": "grok-voice-transcribe-2.0",
    "elevenlabs": "scribe_v2",
    "gemini": "gemini-transcribe-1",
    "deepinfra": "",
}

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "mistral": "https://api.mistral.ai/v1",
    "xai": "https://api.x.ai/v1",
    "elevenlabs": "https://api.elevenlabs.io/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "deepinfra": "https://api.deepinfra.com/v1/openai",
}

KEY_ENV = {
    "openai": ("VOICE_TOOLS_OPENAI_KEY", "OPENAI_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "xai": ("XAI_API_KEY",),
    "elevenlabs": ("ELEVENLABS_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepinfra": ("DEEPINFRA_API_KEY",),
}

_MIME_TYPES = {
    ".mp3": "audio/mpeg", ".mpga": "audio/mpeg", ".mpeg": "audio/mpeg",
    ".wav": "audio/wav", ".m4a": "audio/mp4", ".mp4": "audio/mp4",
    ".aac": "audio/aac", ".flac": "audio/flac", ".ogg": "audio/ogg",
    ".oga": "audio/ogg", ".opus": "audio/opus", ".webm": "audio/webm",
    ".aiff": "audio/aiff", ".aif": "audio/aiff", ".caf": "audio/x-caf",
    ".silk": "audio/silk",
}

# Which remote providers accept each optional request field. Used to fail loudly
# instead of silently dropping an option the configured model cannot honor.
PROMPT_PROVIDERS = frozenset({"openai", "openrouter", "groq", "mistral", "deepinfra"})
DIARIZE_PROVIDERS = frozenset({"xai", "elevenlabs"})
TAG_AUDIO_EVENTS_PROVIDERS = frozenset({"elevenlabs"})


# ---------------------------------------------------------------------------
# Config and credential helpers
# ---------------------------------------------------------------------------
def _yaml_load(text: str) -> Any:
    """Parse YAML with whichever parser Hermes ships, without importing at module load."""
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text)
    except Exception:
        pass
    try:
        from hermes_yaml import safe_load  # type: ignore
        return safe_load(text)
    except Exception:
        pass
    try:
        from ruamel.yaml import YAML  # type: ignore
        return YAML(typ="safe").load(text)
    except Exception:
        return None


def _load_config() -> dict:
    """Load the merged Hermes config, falling back to reading config.yaml directly."""
    for attr in ("load_config", "load_config_readonly"):
        try:
            module = importlib.import_module("hermes_cli.config")
            fn = getattr(module, attr, None)
            if callable(fn):
                cfg = fn()
                if isinstance(cfg, dict):
                    return cfg
        except Exception:
            continue
    try:
        home = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
        path = Path(home) / "config.yaml"
        if path.is_file():
            parsed = _yaml_load(path.read_text(encoding="utf-8", errors="replace"))
            return parsed if isinstance(parsed, dict) else {}
    except Exception:
        logger.debug("Could not read config.yaml directly", exc_info=True)
    return {}


def _transcribe_section(config: dict) -> dict:
    """The plugin's own top-level ``transcribe`` section (not the built-in ``stt``)."""
    section = config.get("transcribe") if isinstance(config, dict) else None
    return section if isinstance(section, dict) else {}


def _section(config: dict, name: str) -> dict:
    value = config.get(name) if isinstance(config, dict) else None
    return value if isinstance(value, dict) else {}


def _env_value(name: str) -> str:
    """Resolve an env var through Hermes' scope-aware readers, then os.environ, then .env."""
    try:
        from agent.secret_scope import get_secret  # type: ignore
        value = get_secret(name)
        if value:
            return str(value).strip()
    except Exception:
        pass
    try:
        from hermes_cli.config import get_env_value  # type: ignore
        value = get_env_value(name)
        if value:
            return str(value).strip()
    except Exception:
        pass
    value = os.environ.get(name)
    if value:
        return str(value).strip()
    try:
        home = os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")
        env_path = Path(home) / ".env"
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, val = line.partition("=")
                if key.strip() == name:
                    return val.strip().strip('"').strip("'")
    except Exception:
        pass
    return ""


def _resolve_key(provider: str, config: dict) -> str:
    """API key for *provider*: ``transcribe.<provider>.api_key`` > env > ``$HERMES_HOME/.env``."""
    section = _section(config, provider)
    config_value = str(section.get("api_key") or "").strip()
    if config_value:
        return config_value
    for env_var in KEY_ENV.get(provider, ()):
        value = _env_value(env_var)
        if value:
            return value
    return ""


def _resolve_provider(config: dict) -> str:
    """Provider name from ``transcribe.provider``, else a key-based autodetect."""
    explicit = str(config.get("provider") or "").strip().lower()
    if explicit:
        return explicit
    for provider in (
        "openai", "openrouter", "groq", "mistral", "xai", "elevenlabs", "deepinfra", "gemini"
    ):
        if _resolve_key(provider, config):
            return provider
    return "none"


def _resolve_model(provider: str, config: dict) -> str:
    """The model is always taken from config; the tool call cannot override it."""
    section = _section(config, provider)
    key = "model_id" if provider == "elevenlabs" else "model"
    value = str(section.get(key) or "").strip()
    if value:
        return value
    env_override = {
        "openai": "STT_OPENAI_MODEL",
        "groq": "STT_GROQ_MODEL",
        "mistral": "STT_MISTRAL_MODEL",
        "xai": "STT_XAI_MODEL",
        "elevenlabs": "STT_ELEVENLABS_MODEL",
    }.get(provider)
    if env_override:
        value = os.environ.get(env_override, "").strip()
        if value:
            return value
    return DEFAULT_MODELS.get(provider, "")


def _resolve_language(
    provider: str, config: dict, override: Optional[str] = None
) -> Optional[str]:
    """Language hint. ``override`` wins; ``"auto"``/blank forces auto-detection."""
    if override is not None:
        value = str(override).strip()
        if not value or value.lower() == "auto":
            return None
        return value
    section = _section(config, provider)
    keys = ("language", "language_code") if provider == "elevenlabs" else ("language",)
    for key in keys:
        value = section.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    value = config.get("language")
    if isinstance(value, str) and value.strip():
        return value.strip()
    value = os.environ.get("HERMES_LOCAL_STT_LANGUAGE")
    if value and value.strip():
        return value.strip()
    return None


def _resolve_prompt(config: dict, override: Optional[str] = None) -> Optional[str]:
    """Vocabulary hint. ``override`` wins; an empty override clears the config prompt."""
    if override is not None:
        value = str(override).strip()
        return value or None
    value = config.get("prompt")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _resolve_diarize(
    provider: str, config: dict, override: Optional[bool] = None
) -> bool:
    if override is not None:
        return bool(override)
    return _truthy(_section(config, provider).get("diarize", False))


def _resolve_tag_audio_events(
    provider: str, config: dict, override: Optional[bool] = None
) -> bool:
    if override is not None:
        return bool(override)
    return _truthy(_section(config, provider).get("tag_audio_events", False))


def _unsupported_option(
    option: str, provider: str, model: str, supported: frozenset
) -> str:
    return (
        f"{option} is not supported by provider '{provider}' (model '{model}'). "
        f"Supported providers: {', '.join(sorted(supported))}. "
        f"Remove the {option} argument or change transcribe.provider in config.yaml."
    )


def _validate_options(
    provider: str,
    model: str,
    prompt: Optional[str],
    diarize: bool,
    tag_audio_events: bool,
) -> Optional[str]:
    """Return a detailed error when the configured model cannot honor an option."""
    if prompt and provider not in PROMPT_PROVIDERS:
        return _unsupported_option("prompt", provider, model, PROMPT_PROVIDERS)
    if diarize and provider not in DIARIZE_PROVIDERS:
        return _unsupported_option("diarize", provider, model, DIARIZE_PROVIDERS)
    if tag_audio_events and provider not in TAG_AUDIO_EVENTS_PROVIDERS:
        return _unsupported_option(
            "tag_audio_events", provider, model, TAG_AUDIO_EVENTS_PROVIDERS
        )
    return None


def _config_number(section: dict, key: str, default: float) -> float:
    try:
        return float(section.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _read_block_error(path: str) -> Optional[str]:
    """Refuse to ship a credential store to an STT provider."""
    try:
        from agent.file_safety import get_read_block_error  # type: ignore
        blocked = get_read_block_error(path)
        if blocked:
            return str(blocked)
    except Exception:
        pass
    name = Path(path).name.lower()
    parts = {part.lower() for part in Path(path).parts}
    if name in {".env", "auth.json"} or "mcp-tokens" in parts:
        return f"Refusing to read a credential store: {path}"
    return None


def _validate_audio(path: str, max_size: int = MAX_FILE_SIZE) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        return f"Audio file not found: {path}"
    if not p.is_file():
        return f"Not a regular file: {path}"
    suffix = p.suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        return (
            f"Unsupported audio format {suffix or '(none)'}: {path}. "
            f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )
    try:
        size = p.stat().st_size
    except OSError as exc:
        return f"Cannot stat audio file: {exc}"
    if size <= 0:
        return f"Audio file is empty: {path}"
    if size > max_size:
        return f"Audio file is too large ({size} bytes > {max_size} bytes): {path}"
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def transcribe(
    file_path: str,
    *,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    diarize: Optional[bool] = None,
    tag_audio_events: Optional[bool] = None,
    speaker_labels: bool = True,
    max_file_mb: Optional[int] = None,
) -> dict:
    """Transcribe *file_path* and return ``{success, transcript, error?, provider?}``.

    Reads the plugin's own ``transcribe`` config section.  Remote providers are
    implemented directly; local Whisper and command providers are not.

    ``language``/``prompt``/``diarize``/``tag_audio_events`` are per-call
    overrides.  ``None`` means "use the config value"; ``language="auto"``
    forces auto-detection.  The model and provider always come from config.
    """
    limit = int(max_file_mb) * 1024 * 1024 if max_file_mb else MAX_FILE_SIZE
    error = _read_block_error(file_path) or _validate_audio(file_path, limit)
    if error:
        return _error(error)
    return _transcribe_with_config(
        file_path,
        language=language,
        prompt=prompt,
        diarize=diarize,
        tag_audio_events=tag_audio_events,
        speaker_labels=speaker_labels,
    )


def _transcribe_with_config(
    file_path: str,
    *,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
    diarize: Optional[bool] = None,
    tag_audio_events: Optional[bool] = None,
    speaker_labels: bool = True,
) -> dict:
    config = _transcribe_section(_load_config())
    if not _truthy(config.get("enabled", True)):
        return _error("Transcription is disabled in config.yaml (transcribe.enabled: false).")

    provider = _resolve_provider(config)
    if provider in ("local", "local_command"):
        return _error(
            "The transcribe-audio plugin only supports remote STT providers. "
            "Set transcribe.provider to openai, openrouter, groq, mistral, xai, "
            "elevenlabs, deepinfra, or gemini."
        )
    if provider == "none":
        return _error(
            "No remote STT provider is configured. Set transcribe.provider in config.yaml "
            "(openai, openrouter, groq, mistral, xai, elevenlabs, deepinfra, gemini) "
            "and provide its API key."
        )
    if provider == "nous":
        return _error(
            "Nous managed STT is not supported by the transcribe-audio plugin. "
            "Set transcribe.provider to a direct provider."
        )
    if provider not in DEFAULT_MODELS:
        return _error(
            f"Unsupported STT provider '{provider}'. Supported: "
            f"{', '.join(sorted(DEFAULT_MODELS))}."
        )

    model = _resolve_model(provider, config)
    resolved_language = _resolve_language(provider, config, language)
    resolved_prompt = _resolve_prompt(config, prompt)
    resolved_diarize = _resolve_diarize(provider, config, diarize)
    resolved_tag_audio_events = _resolve_tag_audio_events(
        provider, config, tag_audio_events
    )
    option_error = _validate_options(
        provider,
        model,
        resolved_prompt,
        resolved_diarize,
        resolved_tag_audio_events,
    )
    if option_error:
        return _error(option_error)

    try:
        if provider in ("openai", "openrouter", "groq", "deepinfra", "mistral"):
            return _transcribe_openai_compatible(
                file_path,
                provider,
                config,
                language=resolved_language,
                prompt=resolved_prompt,
            )
        if provider == "xai":
            return _transcribe_xai(
                file_path,
                config,
                language=resolved_language,
                diarize=resolved_diarize,
                speaker_labels=speaker_labels,
            )
        if provider == "elevenlabs":
            return _transcribe_elevenlabs(
                file_path,
                config,
                language=resolved_language,
                diarize=resolved_diarize,
                tag_audio_events=resolved_tag_audio_events,
                speaker_labels=speaker_labels,
            )
        if provider == "gemini":
            return _transcribe_gemini(
                file_path,
                config,
                language=resolved_language,
            )
    except Exception as exc:
        logger.exception("STT provider %s failed", provider)
        return _error(f"{provider} transcription failed: {exc}")
    return _error(f"Unsupported STT provider '{provider}'.")


def _transcribe_openai_compatible(
    file_path: str,
    provider: str,
    config: dict,
    *,
    language: Optional[str] = None,
    prompt: Optional[str] = None,
) -> dict:
    """OpenAI ``/audio/transcriptions`` shape, shared by OpenAI, OpenRouter, Groq, Mistral and DeepInfra."""
    import requests  # type: ignore

    section = _section(config, provider)
    key = _resolve_key(provider, config)
    if not key:
        envs = ", ".join(KEY_ENV.get(provider, ())) or "an API key"
        return _error(f"{provider} STT needs {envs}.")
    resolved_base = str(
        section.get("base_url")
        or os.environ.get(f"{provider.upper()}_BASE_URL")
        or DEFAULT_BASE_URLS.get(provider, "")
    ).strip().rstrip("/")
    if not resolved_base:
        return _error(f"No base URL configured for {provider} STT.")
    resolved_model = _resolve_model(provider, config)
    if not resolved_model:
        return _error(
            f"No {provider} STT model configured. Set transcribe.{provider}.model in config.yaml."
        )

    prompt = prompt.strip() if isinstance(prompt, str) and prompt.strip() else None
    timeout = _config_number(section, "timeout", DEFAULT_TIMEOUT)

    data: Dict[str, str] = {"model": resolved_model}
    # Mistral and OpenRouter do not need OpenAI's response_format; their default
    # response is parsed by _extract_text either way.
    if provider not in ("mistral", "openrouter"):
        if provider == "openai":
            data["response_format"] = "text" if resolved_model == "whisper-1" else "json"
        else:
            data["response_format"] = "json"
    if language:
        data["language"] = language
    if prompt:
        data["prompt"] = prompt

    url = f"{resolved_base}/audio/transcriptions"
    with open(file_path, "rb") as fh:
        files = {"file": (Path(file_path).name, fh, _mime_type(file_path))}
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            files=files,
            data=data,
            timeout=timeout,
        )
    if response.status_code != 200:
        return _error(f"{provider} STT error (HTTP {response.status_code}): {_response_detail(response)}")
    text = _extract_text(response)
    if not text:
        return {
            "success": False,
            "transcript": "",
            "error": f"{provider} returned an empty transcript",
            "no_speech": True,
            "provider": provider,
        }
    return {"success": True, "transcript": text, "provider": provider}


def _transcribe_xai(
    file_path: str,
    config: dict,
    *,
    language: Optional[str] = None,
    diarize: bool = False,
    speaker_labels: bool = True,
) -> dict:
    import requests  # type: ignore

    section = _section(config, "xai")
    key = _resolve_key("xai", config)
    if not key:
        try:
            from hermes_cli.auth_xai import resolve_xai_http_credentials  # type: ignore
            key = str(resolve_xai_http_credentials().get("api_key") or "").strip()
        except Exception:
            key = ""
    if not key:
        return _error("xAI STT needs XAI_API_KEY or an xAI sign-in.")

    base_url = str(
        section.get("base_url")
        or os.environ.get("XAI_STT_BASE_URL")
        or DEFAULT_BASE_URLS["xai"]
    ).strip().rstrip("/")
    model_name = _resolve_model("xai", config)
    language = language or ""

    data: Dict[str, str] = {"model": model_name}
    if language:
        data["language"] = language
        if _truthy(section.get("format", True)):
            data["format"] = "true"
    if diarize:
        data["diarize"] = "true"

    with open(file_path, "rb") as fh:
        response = requests.post(
            f"{base_url}/stt",
            headers={"Authorization": f"Bearer {key}"},
            files={"file": (Path(file_path).name, fh, _mime_type(file_path))},
            data=data,
            timeout=DEFAULT_TIMEOUT,
        )
    if response.status_code != 200:
        return _error(f"xAI STT error (HTTP {response.status_code}): {_response_detail(response)}")
    text = (
        _extract_diarized_text(response)
        if diarize and speaker_labels
        else _extract_text(response)
    )
    if not text:
        return {
            "success": False,
            "transcript": "",
            "error": "xAI returned an empty transcript",
            "no_speech": True,
            "provider": "xai",
        }
    return {"success": True, "transcript": text, "provider": "xai"}


def _transcribe_elevenlabs(
    file_path: str,
    config: dict,
    *,
    language: Optional[str] = None,
    diarize: bool = False,
    tag_audio_events: bool = False,
    speaker_labels: bool = True,
) -> dict:
    import requests  # type: ignore

    section = _section(config, "elevenlabs")
    key = _resolve_key("elevenlabs", config)
    if not key:
        return _error("ElevenLabs STT needs ELEVENLABS_API_KEY.")

    base_url = str(
        section.get("base_url")
        or os.environ.get("ELEVENLABS_STT_BASE_URL")
        or DEFAULT_BASE_URLS["elevenlabs"]
    ).strip().rstrip("/")
    model_name = _resolve_model("elevenlabs", config)
    language = language or ""

    data: Dict[str, str] = {
        "model_id": model_name,
        "tag_audio_events": str(tag_audio_events).lower(),
        "diarize": str(diarize).lower(),
    }
    if language:
        data["language_code"] = language

    with open(file_path, "rb") as fh:
        response = requests.post(
            f"{base_url}/speech-to-text",
            headers={"xi-api-key": key},
            files={"file": (Path(file_path).name, fh, _mime_type(file_path))},
            data=data,
            timeout=DEFAULT_TIMEOUT,
        )
    if response.status_code != 200:
        return _error(
            f"ElevenLabs STT error (HTTP {response.status_code}): {_response_detail(response)}"
        )
    text = (
        _extract_diarized_text(response)
        if diarize and speaker_labels
        else _extract_text(response)
    )
    if not text:
        return {
            "success": False,
            "transcript": "",
            "error": "ElevenLabs returned an empty transcript",
            "no_speech": True,
            "provider": "elevenlabs",
        }
    return {"success": True, "transcript": text, "provider": "elevenlabs"}


def _transcribe_gemini(
    file_path: str,
    config: dict,
    *,
    language: Optional[str] = None,
) -> dict:
    import requests  # type: ignore

    section = _section(config, "gemini")
    key = _resolve_key("gemini", config)
    if not key:
        return _error("Gemini STT needs GEMINI_API_KEY or GOOGLE_API_KEY.")

    base_url = str(section.get("base_url") or DEFAULT_BASE_URLS["gemini"]).strip().rstrip("/")
    model_name = _resolve_model("gemini", config)

    with open(file_path, "rb") as fh:
        encoded = base64.b64encode(fh.read()).decode("ascii")
    payload: Dict[str, Any] = {
        "model": model_name,
        "input": [{"type": "audio", "data": encoded, "mime_type": _mime_type(file_path)}],
    }
    transcription_config: Dict[str, Any] = {}
    if language:
        transcription_config["language_codes"] = [language]
    if str(section.get("mode") or "").strip().lower() == "smart":
        transcription_config["mode"] = "smart"
    if transcription_config:
        payload["generation_config"] = {"transcription_config": transcription_config}

    response = requests.post(
        f"{base_url}/interactions",
        data=json.dumps(payload),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        timeout=300,
    )
    if response.status_code != 200:
        return _error(f"Gemini STT error (HTTP {response.status_code}): {_response_detail(response)}")
    try:
        body = response.json()
    except Exception:
        return _error("Gemini STT returned a non-JSON response.")
    text = "".join(
        part.get("text") or ""
        for step in body.get("steps") or []
        if step.get("type") == "model_output"
        for part in step.get("content") or []
        if part.get("type") == "text"
    ).strip()
    if not text:
        return {
            "success": False,
            "transcript": "",
            "error": "Gemini returned an empty transcript",
            "no_speech": True,
            "provider": "gemini",
        }
    return {"success": True, "transcript": text, "provider": "gemini"}


# ---------------------------------------------------------------------------
# Response helpers
# ---------------------------------------------------------------------------
def _mime_type(path: str) -> str:
    suffix = Path(path).suffix.lower()
    return _MIME_TYPES.get(suffix) or mimetypes.guess_type(path)[0] or "application/octet-stream"


def _extract_text(response: Any) -> str:
    """Normalize a text/JSON transcription response to a plain string."""
    content_type = str(response.headers.get("content-type") or "").lower()
    if "application/json" in content_type:
        try:
            body = response.json()
        except Exception:
            body = None
        if isinstance(body, dict):
            text = body.get("text")
            if isinstance(text, str):
                return _unwrap_json_text(text).strip()
            error = body.get("error")
            if error:
                raise ValueError(str(error))
    return _unwrap_json_text(str(response.text or "")).strip()


def _extract_diarized_text(response: Any) -> str:
    """Format a diarized JSON response as ``[Speaker N] text`` blocks.

    xAI and ElevenLabs return speaker metadata in ``segments``/``utterances``/
    ``words`` while the top-level ``text`` stays plain. When the provider sent
    no such metadata, fall back to the plain transcript.
    """
    try:
        body = response.json()
    except Exception:
        return _extract_text(response)
    if not isinstance(body, dict):
        return _extract_text(response)

    items: Optional[list] = None
    for key in ("segments", "utterances", "words"):
        value = body.get(key)
        if isinstance(value, list) and value:
            items = value
            break
    if not items:
        return _extract_text(response)

    blocks: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = item.get("text") or item.get("word") or item.get("content") or ""
        if not isinstance(text, str) or not text.strip():
            continue
        speaker = item.get("speaker")
        if speaker is None:
            speaker = item.get("speaker_id")
        if speaker is None:
            speaker = item.get("speaker_label")
        if speaker is None:
            speaker = item.get("channel")
        label = _speaker_label(speaker)
        if blocks and blocks[-1][0] == label:
            blocks[-1] = (label, _join_text(blocks[-1][1], text))
        else:
            blocks.append((label, text.strip()))

    if not blocks:
        return _extract_text(response)
    return "\n".join(f"[{label}] {text}" for label, text in blocks)


def _speaker_label(value: Any) -> str:
    if value is None:
        return "Speaker"
    text = str(value).strip()
    if text.lower().startswith("speaker_"):
        text = text[len("speaker_"):]
    return f"Speaker {text}" if text else "Speaker"


def _join_text(left: str, right: str) -> str:
    """Join transcript fragments without a space before punctuation."""
    right = right.strip()
    if not right:
        return left
    if right[0] in ",.!?;:%)]}":
        return left.rstrip() + right
    return left.rstrip() + " " + right


def _unwrap_json_text(text: str) -> str:
    """Unwrap a double-encoded ``{"text": "..."}`` envelope some gateways return."""
    for _ in range(8):
        candidate = text.strip()
        if not candidate.startswith("{"):
            break
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            break
        if not isinstance(parsed, dict) or not isinstance(parsed.get("text"), str):
            break
        text = parsed["text"]
        if not text.strip():
            break
    return text


def _response_detail(response: Any) -> str:
    try:
        body = response.json()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                return str(error.get("message") or error)
            if isinstance(error, str):
                return error
            for key in ("message", "detail"):
                if isinstance(body.get(key), str):
                    return body[key]
    except Exception:
        pass
    return str(response.text or "")[:300]


def _error(message: str) -> dict:
    return {"success": False, "transcript": "", "error": message}
