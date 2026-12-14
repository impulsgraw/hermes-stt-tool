# hermes-stt-tool

A small Hermes plugin that exposes a **`transcribe-audio`** tool to Hermes chat.

The tool:

1. accepts a path to a **local** audio file (not a remote URL),
2. transcribes it with the remote speech-to-text provider configured under the
   plugin's own top-level **`transcribe`** section in `config.yaml` — this is
   separate from the built-in `stt` section used by Hermes voice mode,
3. writes the transcript into the agent workspace and returns both the
   transcript text and the file path, so the Docker terminal sandbox can read
   the result afterwards.

## Why a separate `transcribe` section?

The built-in `stt` section belongs to Hermes voice mode. This plugin keeps its
own `transcribe` section so you can point the tool at a different provider,
model, or language without changing voice mode. The schema is the same as
`stt`:

```yaml
transcribe:
  enabled: true
  provider: openrouter          # openai | openrouter | groq | mistral | xai | elevenlabs | deepinfra | gemini
  language: en                  # "" = auto-detect
  prompt: ""                    # optional vocabulary hint
  openai:
    model: whisper-1
    # api_key: ...              # optional; otherwise VOICE_TOOLS_OPENAI_KEY / OPENAI_API_KEY
  openrouter:
    model: openai/whisper-large-v3-turbo
    # api_key: ...              # optional; otherwise OPENROUTER_API_KEY
  groq:
    model: whisper-large-v3-turbo
  mistral:
    model: voxtral-mini-latest
  xai:
    model: grok-voice-transcribe-2.0
  elevenlabs:
    model_id: scribe_v2
    language_code: ""
    tag_audio_events: false
    diarize: false
  deepinfra:
    model: ""
  gemini:
    model: gemini-transcribe-1
    mode: verbatim              # verbatim | smart
```

API keys are resolved from `transcribe.<provider>.api_key`, then the provider's
environment variable (or `$HERMES_HOME/.env`):

| Provider | Environment variable |
|---|---|
| `openai` | `VOICE_TOOLS_OPENAI_KEY`, then `OPENAI_API_KEY` |
| `openrouter` | `OPENROUTER_API_KEY` |
| `groq` | `GROQ_API_KEY` |
| `mistral` | `MISTRAL_API_KEY` |
| `xai` | `XAI_API_KEY` |
| `elevenlabs` | `ELEVENLABS_API_KEY` |
| `deepinfra` | `DEEPINFRA_API_KEY` |
| `gemini` | `GEMINI_API_KEY`, then `GOOGLE_API_KEY` |

The plugin also honors its own settings declared in `plugin.yaml`:

```yaml
plugins:
  entries:
    hermes-stt-tool:
      settings:
        output_dir: transcripts   # relative to the agent workspace
        max_file_mb: 25
        speaker_labels: true      # prefix diarized text with [Speaker N]
```

## Why a file, not just text?

The terminal tool may run in an isolated Docker sandbox. A transcript written
to the host's system temp directory would be invisible there, so the plugin
writes it into the **agent workspace** — the host directory Docker bind-mounts
at `/workspace`.

The tool returns a single `path` that is already correct for the current
terminal backend: the sandbox path for Docker, the host path otherwise. The
agent does not need to know whether the terminal is inside or outside a
sandbox, and it does not need to translate anything.

## Install

Copy the `hermes-stt-tool` directory into your Hermes plugins directory:

```bash
cp -R hermes-stt-tool "$HERMES_HOME/plugins/"
hermes plugins enable hermes-stt-tool
```

`$HERMES_HOME` is usually `~/.hermes`. Restart Hermes (or restart the gateway)
after enabling so the new tool is discovered.

## Tool parameters

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `path` | string (required) | — | Local audio file; URLs are rejected |
| `language` | string | config | Language hint. Use `"auto"` to force auto-detection, overriding `transcribe.language`. ElevenLabs expects ISO-639-3 (`eng`, `spa`); other providers use ISO-639-1 (`en`, `es`) |
| `prompt` | string | `transcribe.prompt` | Vocabulary hint. An empty string clears the config prompt. Supported by OpenAI, OpenRouter, Groq, Mistral, and DeepInfra |
| `diarize` | boolean | `transcribe.<provider>.diarize` | Label different speakers. Supported by xAI and ElevenLabs |
| `tag_audio_events` | boolean | `transcribe.elevenlabs.tag_audio_events` | Tag non-speech events such as `(laughter)`. ElevenLabs only |
| `output_path` | string | timestamped file | Where to write the transcript |

The model and provider are **not** tool parameters. They always come from the
`transcribe` section in `config.yaml`, so the LLM cannot switch to a different
model or provider per call.

When `diarize` is enabled and `speaker_labels` is `true`, the transcript is
formatted as:

```text
[Speaker 0] Hello, how are you?
[Speaker 1] I'm fine, thanks.
```

Set `speaker_labels: false` to return the plain transcript even when the
provider returns speaker metadata.

## Use

Ask Hermes to transcribe a file, or call the tool directly:

```json
{
  "path": "/workspace/downloads/meeting.ogg",
  "language": "auto",
  "prompt": "Hermes, Teknium, Nous Research",
  "diarize": true
}
```

The result is JSON:

```json
{
  "success": true,
  "transcript": "…",
  "provider": "openrouter",
  "path": "/workspace/transcripts/transcribe-20261214-191500-ab12cd34.txt"
}
```

The model can then use the path in the terminal, e.g.:

```bash
cat /workspace/transcripts/transcribe-20261214-191500-ab12cd34.txt
```

## Path handling

- Relative paths resolve against the agent workspace.
- Host paths are accepted when they exist on the Hermes host.
- Sandbox paths such as `/workspace/foo.ogg` are mapped back to the host
  workspace.
- `/root/.hermes/...` paths are mapped back to `$HERMES_HOME`.
- URLs are rejected; download the file first.

## Compatibility

The plugin is designed to keep working across Hermes versions:

- **Self-contained remote providers.** The plugin implements the request shapes
  for OpenAI-compatible endpoints, OpenRouter, Groq, Mistral, xAI, ElevenLabs,
  Gemini, and DeepInfra directly. It does not call Hermes' internal
  `transcribe_audio` entry point, because that function reads the built-in
  `stt` section rather than this plugin's `transcribe` section.
- **No hard dependency on internal helpers.** Every Hermes import is optional
  and wrapped in `try/except`. The plugin uses only the documented
  `ctx.register_tool` surface for registration.
- **Config fallback.** If `hermes_cli.config.load_config` is unavailable, the
  plugin reads `$HERMES_HOME/config.yaml` directly with whichever YAML parser
  Hermes ships.

## Options and capability errors

The plugin validates the effective options against the configured provider and
model before sending the request. If an option is not supported, the tool
returns a detailed error instead of silently dropping it, for example:

```json
{
  "success": false,
  "error": "diarize is not supported by provider 'openai' (model 'whisper-1'). Supported providers: elevenlabs, xai. Remove the diarize argument or change transcribe.provider in config.yaml."
}
```

Capability matrix:

| Option | Supported providers |
|---|---|
| `language` | all remote providers |
| `prompt` | `openai`, `openrouter`, `groq`, `mistral`, `deepinfra` |
| `diarize` | `xai`, `elevenlabs` |
| `tag_audio_events` | `elevenlabs` |

## Limitations

- Remote providers only. `transcribe.provider: local`, `local_command`, and
  `nous` are rejected with a clear error; use a direct remote provider.
- Command providers (`transcribe.providers.<name>: type: command`) are not
  implemented.
- Audio files larger than `max_file_mb` are refused before upload.
- Diarization is implemented for xAI and ElevenLabs. Mistral's API supports
  diarization, but this plugin does not send its diarization flag; OpenAI's
  `gpt-4o-transcribe-diarize` model is not implemented.
- For non-Docker remote backends (Modal, Daytona, Vercel Sandbox), the
  `sandbox_path` is best-effort; the file is written to the host workspace and
  the backend's file sync may need a terminal command to pick it up.

## Tests

```bash
python3 -m unittest discover -s tests -v
```
