"""The documented public names exist. Guards against re-exports being
dropped as "unused imports" by a linter autofix."""

from __future__ import annotations

import inspect

import pytest

import wbb
from wbb import filters, filters_alpha


def test_top_level_all_resolves() -> None:
    pytest.importorskip("sdl2")  # some names are lazy display re-exports
    for name in wbb.__all__:
        assert getattr(wbb, name) is not None, name


def test_display_all_resolves() -> None:
    pytest.importorskip("sdl2")
    from wbb import display

    for name in display.__all__:
        assert getattr(display, name) is not None, name


def test_filters_reexports_every_public_alpha_filter() -> None:
    public = [
        n
        for n, obj in vars(filters_alpha).items()
        if inspect.isfunction(obj) and obj.__module__ == filters_alpha.__name__ and not n.startswith("_")
    ]
    assert public
    for name in public:
        assert getattr(filters, name, None) is getattr(filters_alpha, name), name
