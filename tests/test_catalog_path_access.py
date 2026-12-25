"""Preserve error-vs-absence handling across pathlib predicate changes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from tensor_network_editor.app._drafts import load_project_draft
from tensor_network_editor.errors import PackageIOError
from tensor_network_editor.internal.subnetworks._catalog import (
    load_project_subnetwork_catalog,
)
from tensor_network_editor.internal.templates._project_templates import (
    load_project_template_catalog,
)


def _deny_access(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    original_stat = Path.stat
    original_exists = Path.exists
    original_read = Path.read_text

    def denied_stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        if self == target:
            raise PermissionError("synthetic access denial")
        return original_stat(self, *args, **kwargs)

    def exists(self: Path, *args: Any, **kwargs: Any) -> bool:
        # Emulate CPython 3.14's boolean predicate on a 3.12 test host.
        return False if self == target else original_exists(self, *args, **kwargs)

    def denied_read(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == target:
            raise PermissionError("synthetic access denial")
        return original_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied_stat)
    monkeypatch.setattr(Path, "exists", exists)
    monkeypatch.setattr(Path, "read_text", denied_read)


def test_draft_access_error_is_not_a_missing_draft(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "draft.json"
    target.write_text("synthetic existing file", encoding="utf-8")
    _deny_access(monkeypatch, target)
    with pytest.raises(ValueError, match="Could not read draft"):
        load_project_draft(target)


def test_catalog_access_error_is_not_an_empty_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "catalog.json"
    target.write_text("synthetic existing file", encoding="utf-8")
    _deny_access(monkeypatch, target)
    with pytest.raises(PackageIOError):
        load_project_subnetwork_catalog(target)
    with pytest.raises(PackageIOError):
        load_project_template_catalog(target)


def test_missing_paths_keep_existing_empty_behavior(tmp_path: Path) -> None:
    target = tmp_path / "absent.json"
    assert load_project_draft(target) is None
    subnetworks = load_project_subnetwork_catalog(target)
    templates = load_project_template_catalog(target)
    assert not subnetworks.entries and not subnetworks.warnings
    assert not templates.entries and not templates.warnings
