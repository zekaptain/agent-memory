"""Thread-safe size-bounded rotating text log stream for `mem serve`."""

from __future__ import annotations

import contextlib
import io
import os
import re
import threading
from pathlib import Path
from typing import TextIO

DEFAULT_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB per file
DEFAULT_LOG_BACKUP_COUNT = 3  # serve.log.1 .. serve.log.3 (~40 MiB ceiling)
_PRIVATE_FILE_MODE = 0o600
_PRIVATE_DIR_MODE = 0o700


def backup_log_path(path: Path, index: int) -> Path:
    """Return `<path>.<index>` for a rotated log generation."""
    return path.with_name(f"{path.name}.{index}")


def _prune_extra_backups(path: Path, backup_count: int) -> None:
    pattern = re.compile(rf"^{re.escape(path.name)}\.(\d+)$")
    try:
        entries = list(path.parent.iterdir())
    except OSError:
        return
    for entry in entries:
        match = pattern.match(entry.name)
        if match and int(match.group(1)) > backup_count:
            with contextlib.suppress(OSError):
                entry.unlink()


def _open_private_append(path: Path) -> TextIO:
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    fd = os.open(path, flags, _PRIVATE_FILE_MODE)
    with contextlib.suppress(OSError):
        os.fchmod(fd, _PRIVATE_FILE_MODE)
    return os.fdopen(fd, "a", encoding="utf-8", errors="replace", buffering=1)


class RotatingLogStream(io.TextIOBase):
    """Append-only UTF-8 text stream that rotates `<path>` once it exceeds `max_bytes`.

    Intended for `mem serve --log-file`, which owns the only open file descriptor for
    `<path>` so renaming `<path>` -> `<path>.1` never suffers from split-inode writes
    under `launchd` or `systemd --user`.
    """

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        backup_count: int = DEFAULT_LOG_BACKUP_COUNT,
    ) -> None:
        super().__init__()
        if max_bytes < 0:
            raise ValueError("max_bytes must be non-negative")
        if backup_count < 0:
            raise ValueError("backup_count must be non-negative")
        self.path = path.expanduser().resolve()
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self._lock = threading.Lock()
        self._stream: TextIO | None = None
        self._size = 0
        self._closed = False

        if not self.path.parent.exists():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self.path.parent, _PRIVATE_DIR_MODE)

        self._open_and_maybe_rotate()

    encoding = "utf-8"
    errors = "replace"

    @property
    def closed(self) -> bool:
        return self._closed

    def writable(self) -> bool:
        return not self._closed

    def isatty(self) -> bool:
        return False

    def _open_and_maybe_rotate(self) -> None:
        stream = _open_private_append(self.path)
        try:
            self._size = os.fstat(stream.fileno()).st_size
        except OSError:
            self._size = 0
        self._stream = stream
        if self.max_bytes > 0:
            _prune_extra_backups(self.path, self.backup_count)
            if self._size > self.max_bytes:
                self._rotate()

    def _rotate(self) -> None:
        if self._stream is not None:
            with contextlib.suppress(OSError):
                self._stream.flush()
            self._stream.close()
            self._stream = None

        if self.backup_count == 0:
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            fd = os.open(self.path, flags, _PRIVATE_FILE_MODE)
            with contextlib.suppress(OSError):
                os.fchmod(fd, _PRIVATE_FILE_MODE)
            self._stream = os.fdopen(fd, "a", encoding="utf-8", errors="replace", buffering=1)
            self._size = 0
            return

        oldest = backup_log_path(self.path, self.backup_count)
        if oldest.exists():
            with contextlib.suppress(OSError):
                oldest.unlink()
        for idx in range(self.backup_count - 1, 0, -1):
            src = backup_log_path(self.path, idx)
            if src.exists():
                os.replace(src, backup_log_path(self.path, idx + 1))
        if self.path.exists():
            os.replace(self.path, backup_log_path(self.path, 1))
        _prune_extra_backups(self.path, self.backup_count)

        self._stream = _open_private_append(self.path)
        self._size = 0

    def write(self, s: str) -> int:
        if not s:
            return 0
        encoded_len = len(s.encode("utf-8", errors="replace"))
        with self._lock:
            if self._closed or self._stream is None:
                raise ValueError("I/O operation on closed log stream")
            if self.max_bytes > 0 and self._size > 0 and self._size + encoded_len > self.max_bytes:
                self._rotate()
            assert self._stream is not None
            self._stream.write(s)
            self._size += encoded_len
            if "\n" in s:
                self._stream.flush()
        return len(s)

    def flush(self) -> None:
        with self._lock:
            if not self._closed and self._stream is not None:
                self._stream.flush()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._stream is not None:
                with contextlib.suppress(OSError):
                    self._stream.flush()
                self._stream.close()
                self._stream = None
