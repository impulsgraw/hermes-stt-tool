"""Workspace-aware transcript file storage for the ``transcribe-audio`` tool.

The terminal tool may run in an isolated Docker sandbox.  A transcript written
to the Hermes host's system temp directory would be invisible there, so this
module writes the transcript into the agent workspace (the host directory that
Docker bind-mounts at ``/workspace``) and returns both the host path and the
sandbox-visible path.

Path resolution is deliberately defensive: Hermes moves internal helpers
between releases, so every Hermes import is optional and falls back to plain
``os.path`` behavior.
"""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CONTAINER_BACKENDS = frozenset({"docker", "modal", "daytona", "vercel_sandbox"})
DEFAULT_OUTPUT_DIR = "transcripts"


# ---------------------------------------------------------------------------
# Config / environment discovery
# ---------------------------------------------------------------------------
def _load_config() -> dict:
    try:
        from hermes_cli.config import load_config  # type: ignore
        cfg = load_config()
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


def _terminal_config() -> dict:
    cfg = _load_config()
    terminal = cfg.get("terminal") if isinstance(cfg, dict) else None
    return terminal if isinstance(terminal, dict) else {}


def _backend_name() -> str:
    terminal = _terminal_config()
    return str(terminal.get("backend") or os.environ.get("TERMINAL_ENV") or "local").strip().lower()


def _is_container_backend(name: str) -> bool:
    return name in CONTAINER_BACKENDS


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "y"}
    return bool(value)


def _docker_mounts_cwd() -> bool:
    """Whether Docker bind-mounts the host cwd at /workspace."""
    return _truthy(_terminal_config().get("docker_mount_cwd_to_workspace", False))


def _host_workspace(task_id: str) -> str:
    """Host directory that the terminal backend mounts as its workspace."""
    try:
        from agent.runtime_cwd import resolve_agent_cwd  # type: ignore
        return str(resolve_agent_cwd())
    except Exception:
        return os.getcwd()


def _host_cwd_candidate() -> Optional[str]:
    """The host cwd Docker would bind at /workspace, or None when it is not a host dir."""
    raw = os.environ.get("TERMINAL_CWD") or os.getcwd()
    try:
        candidate = os.path.abspath(os.path.expanduser(raw))
    except Exception:
        return None
    if not os.path.isdir(candidate):
        return None
    if candidate.startswith(("/workspace", "/root")):
        return None
    return candidate


def _sandbox_workspace(task_id: str) -> str:
    """Host-side persistent Docker workspace mounted at /workspace."""
    base = os.environ.get("TERMINAL_SANDBOX_DIR") or os.path.join(
        os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes"), "sandboxes"
    )
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", str(task_id or "default"))[:64] or "default"
    return os.path.join(base, "docker", safe, "workspace")


def workspace_info(task_id: str = "default") -> dict:
    """Describe the host workspace and its sandbox-visible mount.

    For Docker, the host cwd is used when ``docker_mount_cwd_to_workspace`` is
    on and the cwd is a real host directory; otherwise the sandbox's own
    persistent workspace (mounted at ``/workspace``) is used.
    """
    backend = _backend_name()
    is_container = _is_container_backend(backend)
    if is_container and backend == "docker":
        host_cwd = _host_cwd_candidate() if _docker_mounts_cwd() else None
        host_root = host_cwd or _sandbox_workspace(task_id)
        container_root = "/workspace"
    elif is_container:
        host_root = _host_workspace(task_id)
        container_root = "/workspace"
    else:
        host_root = _host_workspace(task_id)
        container_root = host_root
    return {
        "backend": backend,
        "host_root": host_root,
        "container_root": container_root,
        "is_container": is_container,
        "cwd_mounted": True,
    }


# ---------------------------------------------------------------------------
# Host <-> sandbox path mapping
# ---------------------------------------------------------------------------
def to_container_path(host_path: str, info: dict) -> str:
    """Map a host path under the workspace to its sandbox-visible path."""
    if not info.get("is_container"):
        return host_path
    try:
        rel = os.path.relpath(host_path, info["host_root"])
        if not rel.startswith(".."):
            return os.path.join(info["container_root"], rel).replace(os.sep, "/")
    except Exception:
        pass
    return host_path


def to_host_path(path: str, info: dict) -> str:
    """Map a sandbox-visible path back to the host workspace."""
    if not info.get("is_container"):
        return path
    container_root = str(info["container_root"]).rstrip("/")
    if path == container_root:
        return info["host_root"]
    if path.startswith(container_root + "/"):
        rel = path[len(container_root) + 1:]
        return os.path.join(info["host_root"], rel)
    # Hermes cache/credential mounts live at /root/.hermes inside containers.
    if path.startswith("/root/.hermes/"):
        try:
            from hermes_constants import get_hermes_home  # type: ignore
            rel = path[len("/root/.hermes/"):]
            return str(Path(get_hermes_home()) / rel)
        except Exception:
            pass
    return path


def resolve_input_path(path: str, task_id: str = "default") -> str:
    """Resolve a model-supplied audio path to a host path.

    Accepts host paths, sandbox paths (``/workspace/...``), ``/root/.hermes``
    paths, and relative paths anchored at the agent workspace.
    """
    info = workspace_info(task_id)
    raw = str(path or "").strip()
    if not raw:
        return raw
    expanded = os.path.expanduser(raw)
    if os.path.isabs(expanded):
        if os.path.exists(expanded):
            return expanded
        mapped = to_host_path(expanded, info)
        if mapped != expanded and os.path.exists(mapped):
            return mapped
        return expanded
    candidate = os.path.join(info["host_root"], expanded)
    if os.path.exists(candidate):
        return candidate
    return os.path.abspath(expanded)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _default_filename() -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"transcribe-{stamp}-{uuid.uuid4().hex[:8]}.txt"


def write_transcript(
    text: str,
    task_id: str = "default",
    output_path: Optional[str] = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    metadata: Optional[dict] = None,
) -> dict:
    """Write *text* into the agent workspace and return host/sandbox paths.

    ``output_path`` may be absolute (host or sandbox path) or relative to the
    workspace.  A directory target gets a generated filename; a target without
    a suffix gets ``.txt`` appended.
    """
    del metadata  # reserved for a future sidecar; the tool result carries metadata
    info = workspace_info(task_id)
    host_root = info["host_root"]

    if output_path:
        target = str(output_path).strip()
        if os.path.isabs(target):
            host_target = to_host_path(target, info)
        else:
            host_target = os.path.join(host_root, target)
        if host_target.endswith(os.sep) or os.path.isdir(host_target):
            host_target = os.path.join(host_target, _default_filename())
        if not Path(host_target).suffix:
            host_target += ".txt"
    else:
        base_dir = os.path.join(host_root, output_dir or DEFAULT_OUTPUT_DIR)
        host_target = os.path.join(base_dir, _default_filename())

    Path(host_target).parent.mkdir(parents=True, exist_ok=True)
    Path(host_target).write_text(text, encoding="utf-8")

    container_path = to_container_path(host_target, info)
    warning = None
    if not info.get("cwd_mounted", True):
        warning = (
            "The terminal backend does not bind-mount the host workspace "
            "(terminal.docker_mount_cwd_to_workspace is false), so the transcript "
            "file may not be visible inside the sandbox."
        )
    return {
        "path": container_path if info.get("is_container") else host_target,
        "host_path": host_target,
        "sandbox_path": container_path,
        "bytes": len(text.encode("utf-8")),
        "workspace": info,
        "warning": warning,
    }
