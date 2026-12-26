import numpy as np
import pytest
import tensorflow as tf

from src.model import build_model
from src.preprocessing import (
    normalize_images,
    prepare_images,
    prepare_single_image,
)


def test_model_input_shape():
    model = build_model()

    assert model.input_shape == (
        None,
        28,
        28,
        1,
    )


def test_model_output_shape():
    model = build_model()

    assert model.output_shape == (
        None,
        10,
    )


def test_model_parameter_count():
    model = build_model()

    assert model.count_params() == 225034


def test_image_preparation():
    images = np.zeros(
        (5, 28, 28),
        dtype=np.uint8,
    )

    result = prepare_images(images)

    assert result.shape == (5, 28, 28, 1)
    assert result.dtype == np.float32


def test_single_image():
    image = np.zeros(
        (28, 28),
        dtype=np.uint8,
    )

    result = prepare_single_image(image)

    assert result.shape == (1, 28, 28, 1)


def test_normalization():
    images = np.full(
        (1, 28, 28),
        255,
        dtype=np.uint8,
    )

    normalized = normalize_images(images)

    assert np.allclose(normalized, 1.0)


def test_invalid_image_dimensions():
    images = np.zeros((1, 32, 32))

    with pytest.raises(ValueError):
        prepare_images(images)


def test_invalid_pixel_values():
    images = np.full(
        (1, 28, 28),
        300,
    )

    with pytest.raises(ValueError):
        prepare_images(images)


def test_prediction_probabilities():
    model = build_model()

    images = np.zeros(
        (2, 28, 28, 1),
        dtype=np.float32,
    )

    predictions = model(
        images,
        training=False,
    ).numpy()

    assert predictions.shape == (2, 10)

    assert np.allclose(
        predictions.sum(axis=1),
        1.0,
        atol=1e-5,
    )


def test_model_save_and_reload(tmp_path):
    model = build_model()

    model_path = tmp_path / "test_model.keras"

    images = np.ones(
        (1, 28, 28, 1),
        dtype=np.float32,
    )

    original = model(
        images,
        training=False,
    ).numpy()

    model.save(model_path)

    loaded_model = tf.keras.models.load_model(
        model_path,
        compile=False,
    )

    restored = loaded_model(
        images,
        training=False,
    ).numpy()

    np.testing.assert_allclose(
        original,
        restored,
        atol=1e-6,
    )
