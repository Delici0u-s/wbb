from __future__ import annotations

import numpy as np
import pytest
from helpers import random_rgba

from wbb import filters

SHAPES = [(1, 1), (3, 7), (64, 48)]
COLOR = [
    filters.colorize(r=0.9, g=1.2, b=1.7, a=0.5),
    filters.brightness(-40),
    filters.contrast(1.8),
    filters.brightness(255),
    filters.contrast(0.0),
]


@pytest.mark.parametrize("w,h", SHAPES)
def test_fused_color_chain_is_bit_identical_to_sequential(rng, w, h) -> None:
    frame = random_rgba(rng, w, h)
    expected = frame
    for f in COLOR:
        expected = f(expected)
    np.testing.assert_array_equal(filters.chain(*COLOR)(frame), expected)


def test_fusion_resumes_after_a_non_lut_filter(rng) -> None:
    frame = random_rgba(rng, 40, 30)
    steps = [COLOR[0], COLOR[1], filters.crop(5, 3, 20, 10), COLOR[2], COLOR[3]]
    expected = frame
    for f in steps:
        expected = f(expected)
    np.testing.assert_array_equal(filters.chain(*steps)(frame), expected)


@pytest.mark.parametrize(
    "f",
    [
        *COLOR,
        filters.grayscale(),
        filters.flip(horizontal=True, vertical=True),
        filters.crop(0, 0, 2, 2),
        filters.scale(5, 3),
        filters.blur(2),
        filters.chain(*COLOR, filters.grayscale()),
    ],
)
def test_filters_do_not_mutate_input(rng, f) -> None:
    frame = random_rgba(rng, 16, 9)
    before = frame.copy()
    out = f(frame)
    np.testing.assert_array_equal(frame, before)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == 4


def test_crop_and_flip_are_zero_copy(rng) -> None:
    frame = random_rgba(rng, 10, 6)
    assert np.shares_memory(filters.crop(1, 1, 4, 3)(frame), frame)
    assert np.shares_memory(filters.flip(horizontal=True)(frame), frame)


def test_scale_output_shape(rng) -> None:
    assert filters.scale(13, 1)(random_rgba(rng, 50, 20)).shape == (1, 13, 4)


def test_grayscale_keeps_alpha(rng) -> None:
    frame = random_rgba(rng, 8, 8)
    out = filters.grayscale()(frame)
    np.testing.assert_array_equal(out[..., 3], frame[..., 3])
    assert (out[..., 0] == out[..., 1]).all() and (out[..., 1] == out[..., 2]).all()


def test_empty_chain_and_identity_pass_through(rng) -> None:
    frame = random_rgba(rng, 4, 4)
    assert filters.chain()(frame) is frame
    assert filters.identity()(frame) is frame
