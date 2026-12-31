"""Atomic single-snapshot state IO and 14-key URL redaction (stdlib only)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

SENSITIVE_QUERY_KEYS = frozenset({
    "password", "passwd", "pass", "pwd",
    "authorization", "auth",
    "apikey", "api_key",
    "access_token", "accesskey",
    "token", "secret", "credential", "key",
})


class BeforeReplaceError(OSError):
    """Failure occurred before os.replace(); existing on-disk snapshot is byte-identical."""


class BeforeReplaceTimeoutError(BeforeReplaceError, TimeoutError):
    """Deadline expired before os.replace(); preserves TimeoutError classification."""


class PostReplaceSyncError(OSError):
    """os.replace() succeeded (new snapshot visible), but parent directory fsync failed."""


def redact_url(source: str) -> str:
    """Redact userinfo and all 14 sensitive query keys (case-insensitive after decoding)."""
    if not isinstance(source, str) or not source or "://" not in source:
        return source if isinstance(source, str) else ""
    try:
        parsed = urlsplit(source)
    except ValueError:
        return "<invalid-url>"
    if not parsed.scheme:
        return source

    netloc = parsed.netloc
    if parsed.username is not None or parsed.password is not None or "@" in netloc:
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port_val = parsed.port
            port = f":{port_val}" if port_val is not None else ""
        except ValueError:
            port = ""
        netloc = f"***@{host}{port}"

    query = parsed.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        redacted = [
            (k, "***" if unquote(k).strip().lower() in SENSITIVE_QUERY_KEYS else v)
            for k, v in pairs
        ]
        query = urlencode(redacted)
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))


def validate_rtsp_url(raw: str) -> str:
    """Validate an RTSP/RTSPS URL (or empty string to clear override)."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("RTSP URL must not contain whitespace or control characters")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"rtsp", "rtsps"} or cleaned[len(parsed.scheme):len(parsed.scheme) + 3] != "://":
        raise ValueError("RTSP URL must start with rtsp:// or rtsps://")
    if not parsed.hostname:
        raise ValueError("RTSP URL must include a valid host")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("RTSP URL has invalid port") from exc
    return cleaned


def ensure_private_dir(path: str | Path, mode: int = 0o700) -> Path:
    """Create directory refusing symlinks and tighten permissions."""
    p = Path(os.path.abspath(str(path)))
    if os.path.islink(p):
        raise BeforeReplaceError(f"refusing symlinked directory: {p}")
    os.makedirs(p, mode=mode, exist_ok=True)
    if os.path.islink(p):
        raise BeforeReplaceError(f"directory became symlink: {p}")
    os.chmod(p, mode)
    return p


def fsync_dir(directory: str | Path) -> None:
    """Flush directory entry metadata to disk."""
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(str(directory), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_state_atomic(
    path: str | Path,
    obj: dict[str, Any],
    *,
    file_mode: int = 0o600,
    dir_mode: int = 0o700,
    fsync_dir_fn: Callable[[str | Path], None] = fsync_dir,
    replace_fn: Callable[[str, str], None] = os.replace,
    chmod_fn: Callable[[str, int], None] = os.chmod,
    fsync_file_fn: Callable[[int], None] = os.fsync,
    mkstemp_fn: Callable[..., tuple[int, str]] = tempfile.mkstemp,
    pre_replace_check: Callable[[], None] | None = None,
) -> None:
    """Atomically write single snapshot JSON distinguishing BeforeReplace vs PostReplaceSync."""
    target = os.path.abspath(str(path))
    directory = os.path.dirname(target) or "."
    tmp: str | None = None
    try:
        if os.path.islink(target):
            raise OSError(f"refusing to write through symlink: {target}")
        ensure_private_dir(directory, mode=dir_mode)
        fd, tmp = mkstemp_fn(prefix=os.path.basename(target) + ".", suffix=".tmp", dir=directory)
        payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            fsync_file_fn(f.fileno())
        chmod_fn(tmp, file_mode)
        if pre_replace_check is not None:
            pre_replace_check()
        replace_fn(tmp, target)
        tmp = None
    except BeforeReplaceError:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise
    except TimeoutError as exc:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise BeforeReplaceTimeoutError(str(exc)) from exc
    except OSError as exc:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise BeforeReplaceError(str(exc)) from exc
    except Exception as exc:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise BeforeReplaceError(str(exc)) from exc

    try:
        fsync_dir_fn(directory)
    except OSError as exc:
        raise PostReplaceSyncError(f"os.replace succeeded but fsync_dir failed: {exc}") from exc


def read_state_snapshot(path: str | Path) -> dict[str, Any] | None:
    """Read source_state.json if present and valid; return None if missing."""
    p = Path(path)
    if not p.is_file() or p.is_symlink():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError(f"Invalid state snapshot format in {p}")
    return data
