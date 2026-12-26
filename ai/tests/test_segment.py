import cv2
import numpy as np
import pytest
from PIL import Image

from src.segment import load_gray, segment


@pytest.mark.parametrize(
    "scale",
    [0.5, 1, 3],
)
@pytest.mark.parametrize(
    "invert",
    [True, False],
)
def test_sequence(scale, invert):
    image = np.zeros(
        (80, 200),
        np.uint8,
    )

    cv2.putText(
        image,
        "007",
        (10, 60),
        0,
        2,
        255,
        3,
    )

    image[5, 5] = 255

    image = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
    )

    batch, boxes = segment(
        255 - image if invert else image,
        3,
    )

    assert batch.shape == (
        3,
        28,
        28,
        1,
    )

    assert boxes == sorted(boxes)

    assert batch.max() > 200


def test_transparent_rotated(tmp_path):
    image = np.zeros(
        (80, 80, 4),
        np.uint8,
    )

    cv2.ellipse(
        image,
        (40, 40),
        (14, 24),
        15,
        0,
        360,
        (255,) * 4,
        4,
    )

    path = tmp_path / "digit.png"

    Image.fromarray(image).save(path)

    batch, _ = segment(
        load_gray(path),
        1,
    )

    assert batch.shape == (
        1,
        28,
        28,
        1,
    )


def test_blank():
    with pytest.raises(ValueError):
        segment(
            np.zeros(
                (50, 50),
                np.uint8,
            )
        )


@pytest.mark.parametrize(
    "gap",
    [30, 20],
)
def test_merged(gap):
    image = np.zeros(
        (80, 100),
        np.uint8,
    )

    for x in (25, 25 + gap):
        cv2.circle(
            image,
            (x, 40),
            15,
            255,
            3,
        )

    with pytest.raises(ValueError):
        segment(image, 2)
