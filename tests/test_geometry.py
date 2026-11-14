from __future__ import annotations

import pytest

from wbb.display.geometry import Anchor, anchored_origin

# (old size, new size) pairs: growing, shrinking, odd deltas, and to/from 1x1.
SIZES = [((100, 50), (300, 70)), ((300, 70), (100, 50)), ((1, 1), (4097, 2161)), ((7, 9), (8, 10))]


@pytest.mark.parametrize("old,new", SIZES)
@pytest.mark.parametrize("origin", [(0, 0), (-1920, -120), (2560, 1440)])
@pytest.mark.parametrize("anchor", list(Anchor))
def test_anchor_point_stays_put(anchor: Anchor, origin, old, new) -> None:
    (x, y), (ow, oh), (nw, nh) = origin, old, new
    nx, ny = anchored_origin(anchor, x, y, ow, oh, nw, nh)

    def point(px: int, py: int, w: int, h: int) -> tuple[float, float]:
        fx = {"left": 0, "right": 1}.get(anchor.value.split("-")[-1], 0.5)
        fy = {"top": 0, "bottom": 1}.get(anchor.value.split("-")[0], 0.5)
        return (px + fx * w, py + fy * h)

    before, after = point(x, y, ow, oh), point(nx, ny, nw, nh)
    # CENTER rounds an odd delta down, so it may drift by half a pixel.
    tol = 0.5 if anchor is Anchor.CENTER else 0
    assert abs(before[0] - after[0]) <= tol
    assert abs(before[1] - after[1]) <= tol


def test_same_size_never_moves() -> None:
    for anchor in Anchor:
        assert anchored_origin(anchor, 13, -7, 640, 360, 640, 360) == (13, -7)
