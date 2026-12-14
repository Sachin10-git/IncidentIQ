"""Tests for safe atomic publication of ingestion files."""

import pytest
from app.ingestion import atomic_files


def test_windows_rename_fallback_publishes_atomically_and_cleans_temporary_file(
    tmp_path, monkeypatch
) -> None:
    destination = tmp_path / "record.json"
    calls = []

    def denied_link(source, target):
        calls.append((source, target))
        raise PermissionError("hard links are denied")

    monkeypatch.setattr(atomic_files.os, "link", denied_link)
    atomic_files.atomic_write_new_file(
        destination, b"record contents", windows_fallback=True
    )

    assert len(calls) == 1
    assert destination.read_bytes() == b"record contents"
    assert list(tmp_path.iterdir()) == [destination]


def test_windows_fallback_does_not_replace_a_concurrently_created_file(
    tmp_path, monkeypatch
) -> None:
    destination = tmp_path / "record.json"
    destination.write_bytes(b"existing")

    def denied_link(source, target):
        raise PermissionError("hard links are denied")

    def destination_exists(source, target):
        raise FileExistsError("destination already exists")

    monkeypatch.setattr(atomic_files.os, "link", denied_link)
    monkeypatch.setattr(atomic_files.os, "rename", destination_exists)
    with pytest.raises(FileExistsError, match="created concurrently"):
        atomic_files.atomic_write_new_file(
            destination, b"replacement", windows_fallback=True
        )

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def test_non_windows_permission_error_does_not_use_rename(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "record.json"

    def denied_link(source, target):
        raise PermissionError("hard links are denied")

    def forbidden_rename(source, target):
        raise AssertionError("rename fallback must be Windows-only")

    monkeypatch.setattr(atomic_files.os, "link", denied_link)
    monkeypatch.setattr(atomic_files.os, "rename", forbidden_rename)
    with pytest.raises(PermissionError, match="hard links are denied"):
        atomic_files.atomic_write_new_file(
            destination, b"record", windows_fallback=False
        )

    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_other_link_errors_are_not_hidden_by_windows_fallback(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "record.json"

    def failed_link(source, target):
        raise OSError("disk failure")

    def forbidden_rename(source, target):
        raise AssertionError("non-permission link errors must not trigger fallback")

    monkeypatch.setattr(atomic_files.os, "link", failed_link)
    monkeypatch.setattr(atomic_files.os, "rename", forbidden_rename)
    with pytest.raises(OSError, match="disk failure"):
        atomic_files.atomic_write_new_file(
            destination, b"record", windows_fallback=True
        )

    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []
