from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import SEED, VALIDATION_SIZE


def load_dataset():
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train, x_val, y_train, y_val = train_test_split(
        x_train,
        y_train,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=y_train,
    )

    return (
        (x_train, y_train),
        (x_val, y_val),
        (x_test, y_test),
    )


def display_dataset_information(dataset) -> None:
    names = ["Training", "Validation", "Testing"]

    for name, (images, labels) in zip(
        names,
        dataset,
        strict=True,
    ):
        print(f"\n{name} dataset")
        print(f"Images: {images.shape}")
        print(f"Labels: {labels.shape}")
        print(f"Data type: {images.dtype}")
        print(f"Minimum pixel: {images.min()}")
        print(f"Maximum pixel: {images.max()}")
        print(f"Classes: {np.unique(labels)}")
        print(f"Distribution: {np.bincount(labels)}")


def save_sample_images(
    images: np.ndarray,
    labels: np.ndarray,
    destination: Path,
) -> None:
    fig, axes = plt.subplots(
        2,
        5,
        figsize=(12, 6),
    )

    for digit, axis in enumerate(axes.flat):
        index = np.flatnonzero(labels == digit)[0]

        axis.imshow(
            images[index],
            cmap="gray",
        )

        axis.set_title(f"Digit {digit}")
        axis.axis("off")

    fig.suptitle("DigitVision AI — MNIST Samples")

    fig.tight_layout()

    fig.savefig(
        destination,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)


if __name__ == "__main__":
    from src.config import create_run_directory

    dataset = load_dataset()

    display_dataset_information(dataset)

    output_dir = create_run_directory("dataset")

    save_sample_images(
        dataset[0][0],
        dataset[0][1],
        output_dir / "mnist_samples.png",
    )

    print(f"\nVisualization saved to {output_dir}")
