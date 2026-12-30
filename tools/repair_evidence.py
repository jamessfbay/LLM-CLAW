"""Read bounded, hash-verified local evidence without following symlinks."""

import hashlib
import os
from pathlib import Path
import re
import stat
from contextlib import ExitStack


_MAX_BYTES = 128 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024
_SUFFIXES = {".ndjson", ".log", ".stderr"}


def read_verified(folder: Path, expected: dict[str, str]) -> dict[str, bytes]:
    """Return exact bytes for expected basenames, or raise ValueError.

    Reject unsafe names, symlinks (including folder components), nonregular
    files, invalid digests, missing files, hash mismatches, and total content
    exceeding 128 MiB. Unlisted files are ignored; empty files are allowed.
    """
    if not isinstance(folder, Path) or not isinstance(expected, dict):
        raise ValueError("Expected a Path and a digest dictionary")
    entries = list(expected.items())
    for name, digest in entries:
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or any(char in name for char in ("/", "\\", "\x00"))
            or Path(name).suffix not in _SUFFIXES
        ):
            raise ValueError("Expected an allowed evidence basename")
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Expected a lowercase SHA256 digest")

    result = {}
    total = 0
    try:
        with ExitStack() as stack:
            directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            directory = os.open(folder.anchor or ".", directory_flags)
            stack.callback(os.close, directory)
            parts = folder.parts[1:] if folder.anchor else folder.parts
            for part in parts:
                directory = os.open(part, directory_flags, dir_fd=directory)
                stack.callback(os.close, directory)
            for name, digest in entries:
                fd = os.open(
                    name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                    dir_fd=directory,
                )
                with os.fdopen(fd, "rb") as stream:
                    metadata = os.fstat(stream.fileno())
                    if not stat.S_ISREG(metadata.st_mode):
                        raise ValueError("Evidence must be a regular file")
                    if metadata.st_size > _MAX_BYTES - total:
                        raise ValueError("Evidence exceeds the total byte limit")
                    chunks = []
                    hasher = hashlib.sha256()
                    while True:
                        chunk = stream.read(min(_CHUNK_BYTES, _MAX_BYTES - total + 1))
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > _MAX_BYTES:
                            raise ValueError("Evidence exceeds the total byte limit")
                        chunks.append(chunk)
                        hasher.update(chunk)
                    if hasher.hexdigest() != digest:
                        raise ValueError("Evidence SHA256 mismatch")
                    result[name] = b"".join(chunks)
    except (OSError, RuntimeError) as exc:
        raise ValueError("Unable to read evidence safely") from exc
    return result
