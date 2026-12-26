import numpy as np


def prepare_images(images: np.ndarray) -> np.ndarray:
    images = np.asarray(images)

    if images.ndim == 3:
        images = np.expand_dims(images, axis=-1)

    if images.ndim != 4:
        raise ValueError("Expected a batch of grayscale images.")

    if images.shape[1:] != (28, 28, 1):
        raise ValueError(f"Invalid image shape: {images.shape}")

    if images.shape[0] == 0:
        raise ValueError("Image batch cannot be empty.")

    if not np.isfinite(images).all():
        raise ValueError("Images contain invalid numerical values.")

    if images.min() < 0 or images.max() > 255:
        raise ValueError("Pixel values must be between 0 and 255.")

    return images.astype(np.float32)


def normalize_images(images: np.ndarray) -> np.ndarray:
    return prepare_images(images) / 255.0


def prepare_single_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)

    if image.shape == (28, 28):
        image = image[np.newaxis, ..., np.newaxis]

    elif image.shape == (28, 28, 1):
        image = image[np.newaxis, ...]

    else:
        raise ValueError("Expected a 28x28 grayscale image.")

    return prepare_images(image)
