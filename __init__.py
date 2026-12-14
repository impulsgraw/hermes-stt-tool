"""hermes-stt-tool — expose a ``transcribe-audio`` tool to Hermes chat.

The tool accepts a local audio file, transcribes it with the remote
speech-to-text provider configured under the plugin's own top-level
``transcribe`` section in ``config.yaml`` (independent of the built-in ``stt``
section used by Hermes voice mode), and writes the transcript into the agent
workspace so the Docker terminal sandbox can read it.

The module is import-light: the STT and storage helpers are imported lazily
inside the handler, so a missing optional dependency never breaks plugin
loading.
"""

from __future__ import annotations

import importlib
import json
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

_SETTINGS: Dict[str, Any] = {
    "output_dir": "transcripts",
    "max_file_mb": 25,
}

SCHEMA = {
    "name": "transcribe-audio",
    "description": (
        "Transcribe a local audio file with the remote speech-to-text provider "
        "configured in the plugin's `transcribe` section of config.yaml. Returns "
        "the transcript text and writes it to a file in the agent workspace; use "
        "the returned path from the terminal sandbox."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Path to a local audio file (not a URL). Relative paths resolve "
                    "against the agent workspace; container paths such as "
                    "/workspace/foo.ogg are mapped back to the host workspace."
                ),
            },
            "model": {
                "type": "string",
                "description": (
                    "Optional STT model override. Defaults to "
                    "transcribe.<provider>.model in config.yaml."
                ),
            },
            "output_path": {
                "type": "string",
                "description": (
                    "Optional path for the transcript file. Defaults to a timestamped "
                    ".txt file under the plugin's output_dir in the agent workspace."
                ),
            },
        },
        "required": ["path"],
    },
}


def _error(message: str) -> str:
    return json.dumps(
        {"success": False, "transcript": "", "error": message}, ensure_ascii=False
    )


def _load_modules():
    """Import the plugin's sibling modules under either package or flat layout."""
    try:
        from . import stt_backend, transcript_store  # type: ignore
        return stt_backend, transcript_store
    except Exception:
        package = __package__ or ""
        prefix = f"{package}." if package else ""
        stt_backend = importlib.import_module(f"{prefix}stt_backend")
        transcript_store = importlib.import_module(f"{prefix}transcript_store")
        return stt_backend, transcript_store


def _handle_transcribe_audio(args: Dict[str, Any], **kwargs: Any) -> str:
    """Tool handler: always returns a JSON string, never raises."""
    try:
        stt_backend, transcript_store = _load_modules()
    except Exception as exc:
        logger.exception("transcribe-audio helper import failed")
        return _error(f"transcribe-audio is unavailable: {exc}")

    try:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return _error("path is required (a local audio file, not a URL)")
        if raw_path.lower().startswith(("http://", "https://")):
            return _error(
                "path must be a local audio file, not a URL. Download the file first."
            )

        task_id = str(kwargs.get("task_id") or "default")
        host_path = transcript_store.resolve_input_path(raw_path, task_id)

        model = args.get("model")
        model = str(model).strip() if isinstance(model, str) and model.strip() else None

        result = stt_backend.transcribe(
            host_path,
            model=model,
            max_file_mb=_SETTINGS.get("max_file_mb"),
        )
        if not result.get("success"):
            return json.dumps(
                {"success": False, "error": result.get("error") or "Transcription failed"},
                ensure_ascii=False,
            )

        transcript = str(result.get("transcript") or "")
        written = transcript_store.write_transcript(
            transcript,
            task_id=task_id,
            output_path=args.get("output_path"),
            output_dir=str(_SETTINGS.get("output_dir") or "transcripts"),
            metadata=result,
        )

        payload: Dict[str, Any] = {
            "success": True,
            "transcript": transcript,
            "provider": result.get("provider"),
            "path": written["path"],
        }
        if result.get("no_speech"):
            payload["no_speech"] = True
        return json.dumps(payload, ensure_ascii=False)
    except Exception as exc:
        logger.exception("transcribe-audio failed")
        return _error(f"transcribe-audio failed: {exc}")


def register(ctx) -> None:
    """Register the ``transcribe-audio`` tool."""
    global _SETTINGS
    get_config = getattr(ctx, "get_config", None)
    if callable(get_config):
        try:
            _SETTINGS = {
                "output_dir": str(
                    get_config("output_dir", default="transcripts") or "transcripts"
                ),
                "max_file_mb": int(get_config("max_file_mb", default=25) or 25),
            }
        except Exception:
            logger.debug("Could not read plugin settings; using defaults", exc_info=True)

    ctx.register_tool(
        name="transcribe-audio",
        toolset="stt_tool",
        schema=SCHEMA,
        handler=_handle_transcribe_audio,
        description=SCHEMA["description"],
        emoji="🎙️",
    )
