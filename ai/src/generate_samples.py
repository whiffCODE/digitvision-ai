from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]

SAMPLES_DIR = BASE_DIR / "samples"


def generate_samples():
    _, (images, labels) = tf.keras.datasets.mnist.load_data()

    single_dir = SAMPLES_DIR / "single"
    multiple_dir = SAMPLES_DIR / "multiple"
    invalid_dir = SAMPLES_DIR / "invalid"

    for directory in (
        single_dir,
        multiple_dir,
        invalid_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    generated = {}

    for digit in range(10):
        indices = np.flatnonzero(labels == digit)

        generated[digit] = images[indices[0]]

        path = single_dir / f"digit_{digit}.png"

        if not path.exists():
            Image.fromarray(generated[digit]).save(path)

    sequences = [
        "007",
        "2026",
        "12345",
        "90817",
        "0123456789",
    ]

    for sequence in sequences:
        crops = []
        occurrences = {}

        for character in sequence:
            digit = int(character)

            index = occurrences.get(
                digit,
                0,
            )

            candidates = np.flatnonzero(labels == digit)

            image = images[candidates[index]]

            crops.append(image)

            occurrences[digit] = index + 1

        combined = np.hstack(crops)

        dark_path = multiple_dir / f"sequence_{sequence}.png"

        light_path = multiple_dir / f"sequence_{sequence}_white.png"

        if not dark_path.exists():
            Image.fromarray(combined).save(dark_path)

        if not light_path.exists():
            Image.fromarray(255 - combined).save(light_path)

    blank = np.zeros(
        (100, 300),
        dtype=np.uint8,
    )

    blank_path = invalid_dir / "blank.png"

    if not blank_path.exists():
        Image.fromarray(blank).save(blank_path)

    print(f"Sample images available in {SAMPLES_DIR}")


if __name__ == "__main__":
    generate_samples()
