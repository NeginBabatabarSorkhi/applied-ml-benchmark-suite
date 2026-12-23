"""Confine local reads and atomic publication to an explicit data directory."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from . import DatasetError


class Directory:
    def __init__(self, path: Path, fd: int | None):
        self.path = path
        self.fd = fd

    def entry(self, name: str) -> Path:
        # POSIX uses a pinned directory descriptor. Windows uses native paths.
        path = self.path / name
        if self.fd is None:
            if (
                self.path.resolve() != self.path
                or path.is_symlink()
                or path.is_junction()
            ):
                raise DatasetError("Unsafe link in dataset path.")
            return path
        return Path(name)

    def read(self, name: str, limit: int | None = None) -> bytes:
        fd = os.open(
            self.entry(name),
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0),
            dir_fd=self.fd,
        )
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise DatasetError("Expected a regular file.")
            return stream.read() if limit is None else stream.read(limit + 1)

    def publish(self, name: str, content: bytes) -> None:
        temp = self.entry(f".prepare-{uuid4().hex}")
        fd = os.open(
            temp,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
            0o600,
            dir_fd=self.fd,
        )
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temp, self.entry(name), src_dir_fd=self.fd, dst_dir_fd=self.fd)
            except FileExistsError:
                if self.read(name, len(content)) != content:
                    raise DatasetError(
                        "Existing destination differs; refusing overwrite."
                    ) from None
        finally:
            os.unlink(temp, dir_fd=self.fd)


@contextmanager
def directory(
    root: Path, *, raw: bool = False, create: bool = False
) -> Iterator[Directory]:
    """Open the configured root or its single raw child; reject directory links."""
    path = root.absolute()
    if os.name == "nt":
        if path.resolve() != path or path.is_junction():
            raise DatasetError("Unsafe dataset root.")
        if raw:
            path = path / "raw"
            if path.is_symlink() or path.is_junction():
                raise DatasetError("Unsafe raw directory.")
            if create:
                path.mkdir(exist_ok=True)
        yield Directory(path, None)
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    # Walk from the filesystem anchor so intermediate symlinks are rejected too.
    fd = os.open(path.anchor, flags)
    try:
        for part in path.parts[1:]:
            next_fd = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        if raw:
            if create:
                try:
                    os.mkdir("raw", mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            next_fd = os.open("raw", flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
            path = path / "raw"
        yield Directory(path, fd)
    finally:
        os.close(fd)
