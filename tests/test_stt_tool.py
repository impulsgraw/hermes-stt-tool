"""Unit tests for the hermes-stt-tool plugin.

These tests do not need a running Hermes instance.  They exercise the
self-contained helpers (validation, config resolution, path mapping, file
writing) and the tool handler with fake sibling modules.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN_ROOT))

import stt_backend  # noqa: E402
import transcript_store  # noqa: E402


def _load_plugin_module():
    """Load the plugin package so its relative imports resolve in tests."""
    name = "hermes_stt_tool_test"
    spec = importlib.util.spec_from_file_location(
        name,
        PLUGIN_ROOT / "__init__.py",
        submodule_search_locations=[str(PLUGIN_ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class TestValidation(unittest.TestCase):
    def test_missing_file(self):
        self.assertIn("not found", stt_backend._validate_audio("/nonexistent/audio.ogg"))

    def test_unsupported_format(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as fh:
            fh.write(b"not audio")
            path = fh.name
        try:
            self.assertIn("Unsupported audio format", stt_backend._validate_audio(path))
        finally:
            os.unlink(path)

    def test_valid_audio(self):
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as fh:
            fh.write(b"OggS")
            path = fh.name
        try:
            self.assertIsNone(stt_backend._validate_audio(path))
        finally:
            os.unlink(path)

    def test_size_limit(self):
        with tempfile.NamedTemporaryFile(suffix=".ogg", delete=False) as fh:
            fh.write(b"OggS")
            path = fh.name
        try:
            self.assertIn("too large", stt_backend._validate_audio(path, max_size=1))
        finally:
            os.unlink(path)


class TestConfigResolution(unittest.TestCase):
    def test_explicit_provider(self):
        self.assertEqual(stt_backend._resolve_provider({"provider": "groq"}), "groq")

    def test_autodetect_provider_from_key(self):
        original = stt_backend._env_value
        stt_backend._env_value = (
            lambda name: "test-key" if name == "GROQ_API_KEY" else ""
        )
        try:
            self.assertEqual(stt_backend._resolve_provider({}), "groq")
        finally:
            stt_backend._env_value = original

    def test_openrouter_provider(self):
        self.assertEqual(
            stt_backend._resolve_provider({"provider": "openrouter"}), "openrouter"
        )

    def test_openrouter_model(self):
        stt = {"openrouter": {"model": "openai/whisper-large-v3-turbo"}}
        self.assertEqual(
            stt_backend._resolve_model("openrouter", stt),
            "openai/whisper-large-v3-turbo",
        )

    def test_transcribe_section_is_separate_from_stt(self):
        config = {
            "stt": {"provider": "openai"},
            "transcribe": {"provider": "openrouter"},
        }
        self.assertEqual(
            stt_backend._transcribe_section(config), {"provider": "openrouter"}
        )
        self.assertEqual(stt_backend._transcribe_section({"stt": {}}), {})

    def test_model_from_config(self):
        config = {"groq": {"model": "custom-model"}}
        self.assertEqual(stt_backend._resolve_model("groq", config), "custom-model")

    def test_language_precedence(self):
        config = {"language": "en", "groq": {"language": "de"}}
        self.assertEqual(stt_backend._resolve_language("groq", config), "de")
        self.assertEqual(stt_backend._resolve_language("openai", config), "en")

    def test_language_override(self):
        config = {"language": "en", "groq": {"language": "de"}}
        self.assertEqual(stt_backend._resolve_language("groq", config, "fr"), "fr")

    def test_language_auto(self):
        config = {"language": "en", "groq": {"language": "de"}}
        self.assertIsNone(stt_backend._resolve_language("groq", config, "auto"))
        self.assertIsNone(stt_backend._resolve_language("groq", config, ""))

    def test_prompt_resolution(self):
        config = {"prompt": "Hermes"}
        self.assertEqual(stt_backend._resolve_prompt(config), "Hermes")
        self.assertEqual(stt_backend._resolve_prompt(config, "Teknium"), "Teknium")
        self.assertIsNone(stt_backend._resolve_prompt(config, ""))

    def test_diarize_resolution(self):
        config = {"xai": {"diarize": True}}
        self.assertTrue(stt_backend._resolve_diarize("xai", config))
        self.assertFalse(stt_backend._resolve_diarize("xai", config, False))
        self.assertTrue(stt_backend._resolve_diarize("xai", config, True))

    def test_tag_audio_events_resolution(self):
        config = {"elevenlabs": {"tag_audio_events": True}}
        self.assertTrue(stt_backend._resolve_tag_audio_events("elevenlabs", config))
        self.assertFalse(
            stt_backend._resolve_tag_audio_events("elevenlabs", config, False)
        )

    def test_validate_options(self):
        self.assertIsNone(
            stt_backend._validate_options("openai", "whisper-1", "hint", False, False)
        )
        self.assertIn(
            "prompt is not supported",
            stt_backend._validate_options("xai", "grok", "hint", False, False),
        )
        self.assertIn(
            "diarize is not supported",
            stt_backend._validate_options("openai", "whisper-1", None, True, False),
        )
        self.assertIn(
            "tag_audio_events is not supported",
            stt_backend._validate_options("xai", "grok", None, False, True),
        )

    def test_truthy(self):
        for value in (True, 1, "true", "yes", "on"):
            self.assertTrue(stt_backend._truthy(value))
        for value in (False, 0, "false", "no", "off", ""):
            self.assertFalse(stt_backend._truthy(value))


class TestPathMapping(unittest.TestCase):
    def test_to_container_path(self):
        info = {
            "is_container": True,
            "host_root": "/host/ws",
            "container_root": "/workspace",
        }
        self.assertEqual(
            transcript_store.to_container_path("/host/ws/a.txt", info),
            "/workspace/a.txt",
        )

    def test_to_host_path(self):
        info = {
            "is_container": True,
            "host_root": "/host/ws",
            "container_root": "/workspace",
        }
        self.assertEqual(
            transcript_store.to_host_path("/workspace/a.txt", info),
            "/host/ws/a.txt",
        )

    def test_non_container_is_identity(self):
        info = {
            "is_container": False,
            "host_root": "/host/ws",
            "container_root": "/host/ws",
        }
        self.assertEqual(
            transcript_store.to_container_path("/host/ws/a.txt", info),
            "/host/ws/a.txt",
        )


class TestWriteTranscript(unittest.TestCase):
    def test_write_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = {
                "backend": "local",
                "is_container": False,
                "host_root": tmp,
                "container_root": tmp,
            }
            original = transcript_store.workspace_info
            transcript_store.workspace_info = lambda task_id="default": info
            try:
                written = transcript_store.write_transcript("hello", output_dir="out")
                self.assertTrue(Path(written["host_path"]).is_file())
                self.assertEqual(Path(written["host_path"]).read_text(), "hello")
                self.assertEqual(written["bytes"], 5)
            finally:
                transcript_store.workspace_info = original

    def test_write_explicit_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            info = {
                "backend": "local",
                "is_container": False,
                "host_root": tmp,
                "container_root": tmp,
            }
            original = transcript_store.workspace_info
            transcript_store.workspace_info = lambda task_id="default": info
            try:
                written = transcript_store.write_transcript(
                    "hello", output_path="custom/result"
                )
                self.assertTrue(written["host_path"].endswith("result.txt"))
                self.assertTrue(Path(written["host_path"]).is_file())
            finally:
                transcript_store.workspace_info = original


class TestHandler(unittest.TestCase):
    def setUp(self):
        self.module = _load_plugin_module()

    def test_register(self):
        class FakeCtx:
            def __init__(self):
                self.tools = []

            def get_config(self, key, default=None):
                return default

            def register_tool(self, **kwargs):
                self.tools.append(kwargs)

        ctx = FakeCtx()
        self.module.register(ctx)
        self.assertEqual(len(ctx.tools), 1)
        self.assertEqual(ctx.tools[0]["name"], "transcribe-audio")
        self.assertEqual(ctx.tools[0]["toolset"], "stt_tool")

    def test_handler_success(self):
        class FakeStt:
            calls = []

            @staticmethod
            def transcribe(path, **kwargs):
                FakeStt.calls.append(kwargs)
                return {"success": True, "transcript": "hello", "provider": "fake"}

        class FakeStore:
            @staticmethod
            def resolve_input_path(path, task_id="default"):
                return path

            @staticmethod
            def write_transcript(text, **kwargs):
                return {
                    "path": "/workspace/t.txt",
                    "host_path": "/host/t.txt",
                    "sandbox_path": "/workspace/t.txt",
                    "bytes": len(text),
                }

        self.module._load_modules = lambda: (FakeStt, FakeStore)
        result = json.loads(
            self.module._handle_transcribe_audio({"path": "/tmp/a.ogg"}, task_id="t")
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["transcript"], "hello")
        self.assertEqual(result["path"], "/workspace/t.txt")
        call = FakeStt.calls[0]
        self.assertIsNone(call["language"])
        self.assertIsNone(call["prompt"])
        self.assertIsNone(call["diarize"])
        self.assertIsNone(call["tag_audio_events"])
        self.assertTrue(call["speaker_labels"])

    def test_handler_passes_options(self):
        class FakeStt:
            calls = []

            @staticmethod
            def transcribe(path, **kwargs):
                FakeStt.calls.append(kwargs)
                return {"success": True, "transcript": "hello", "provider": "fake"}

        class FakeStore:
            @staticmethod
            def resolve_input_path(path, task_id="default"):
                return path

            @staticmethod
            def write_transcript(text, **kwargs):
                return {"path": "/workspace/t.txt"}

        self.module._load_modules = lambda: (FakeStt, FakeStore)
        result = json.loads(
            self.module._handle_transcribe_audio(
                {
                    "path": "/tmp/a.ogg",
                    "language": "auto",
                    "prompt": "Hermes",
                    "diarize": True,
                    "tag_audio_events": False,
                },
                task_id="t",
            )
        )
        self.assertTrue(result["success"])
        call = FakeStt.calls[0]
        self.assertEqual(call["language"], "auto")
        self.assertEqual(call["prompt"], "Hermes")
        self.assertTrue(call["diarize"])
        self.assertFalse(call["tag_audio_events"])

    def test_schema_has_no_model_or_provider(self):
        properties = self.module.SCHEMA["parameters"]["properties"]
        self.assertNotIn("model", properties)
        self.assertNotIn("provider", properties)
        for key in ("language", "prompt", "diarize", "tag_audio_events"):
            self.assertIn(key, properties)

    def test_handler_rejects_url(self):
        result = json.loads(
            self.module._handle_transcribe_audio(
                {"path": "https://example.com/a.ogg"}, task_id="t"
            )
        )
        self.assertFalse(result["success"])
        self.assertIn("not a URL", result["error"])

    def test_handler_requires_path(self):
        result = json.loads(self.module._handle_transcribe_audio({}, task_id="t"))
        self.assertFalse(result["success"])
        self.assertIn("path is required", result["error"])


class _FakeResponse:
    def __init__(self, body):
        self._body = body
        self.headers = {"content-type": "application/json"}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class TestDiarizedText(unittest.TestCase):
    def test_segments(self):
        response = _FakeResponse(
            {
                "text": "Hello world",
                "segments": [
                    {"text": "Hello", "speaker": 0},
                    {"text": "world", "speaker": 0},
                    {"text": "Hi", "speaker": 1},
                ],
            }
        )
        self.assertEqual(
            stt_backend._extract_diarized_text(response),
            "[Speaker 0] Hello world\n[Speaker 1] Hi",
        )

    def test_words(self):
        response = _FakeResponse(
            {
                "text": "Hello, world.",
                "words": [
                    {"text": "Hello", "speaker_id": "speaker_0"},
                    {"text": ",", "speaker_id": "speaker_0"},
                    {"text": "world", "speaker_id": "speaker_0"},
                    {"text": ".", "speaker_id": "speaker_0"},
                ],
            }
        )
        self.assertEqual(
            stt_backend._extract_diarized_text(response),
            "[Speaker 0] Hello, world.",
        )

    def test_falls_back_to_plain_text(self):
        response = _FakeResponse({"text": "plain"})
        self.assertEqual(stt_backend._extract_diarized_text(response), "plain")


if __name__ == "__main__":
    unittest.main()
