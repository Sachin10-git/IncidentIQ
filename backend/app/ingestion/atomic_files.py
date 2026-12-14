"""Atomic creation helpers for immutable raw ingestion files."""

import os
import tempfile
from pathlib import Path


def atomic_write_new_file(
    destination: Path,
    raw_bytes: bytes,
    *,
    windows_fallback: bool | None = None,
) -> None:
    """Create a file atomically without replacing an existing destination.

    A same-directory hard link provides atomic no-clobber publication on
    platforms that permit it. Windows may deny hard-link creation even when
    the caller can write the directory; there, ``os.rename`` is an atomic
    same-volume operation that also fails if the destination already exists.
    """

    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    use_windows_fallback = os.name == "nt" if windows_fallback is None else windows_fallback

    try:
        with os.fdopen(file_descriptor, "wb") as temporary_file:
            temporary_file.write(raw_bytes)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        try:
            os.link(temporary_path, destination)
        except FileExistsError as exc:
            raise FileExistsError(f"Destination was created concurrently: {destination}") from exc
        except PermissionError as link_error:
            if not use_windows_fallback:
                raise
            try:
                os.rename(temporary_path, destination)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"Destination was created concurrently: {destination}"
                ) from exc
            except OSError:
                raise link_error
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
