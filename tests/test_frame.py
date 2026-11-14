from __future__ import annotations

import numpy as np
from helpers import random_rgba

from wbb.frame import Frame


def test_crop_is_a_view_with_inherited_identity(rng) -> None:
    data = random_rgba(rng, 20, 10)
    f = Frame(data=data, width=20, height=10, frame_id=7, timestamp=1.5)
    c = f.crop(3, 2, 5, 4)
    assert (c.width, c.height, c.frame_id, c.timestamp) == (5, 4, 7, 1.5)
    assert c.data.shape == (4, 5, 4)
    assert np.shares_memory(c.data, data)


def test_copy_detaches(rng) -> None:
    data = random_rgba(rng, 3, 2)
    out = Frame(data=data, width=3, height=2, frame_id=1).copy()
    out[...] = 0
    assert data.any()


def test_save_roundtrip(tmp_path, rng) -> None:
    from PIL import Image

    data = random_rgba(rng, 9, 5)
    path = tmp_path / "f.png"
    Frame(data=data, width=9, height=5, frame_id=1).save(path)
    np.testing.assert_array_equal(np.asarray(Image.open(path)), data)
