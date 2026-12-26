import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.preprocessing import prepare_single_image


def predict_digit(
    model: tf.keras.Model,
    image: np.ndarray,
) -> dict:
    prepared_image = prepare_single_image(image)

    probabilities = model(
        prepared_image,
        training=False,
    ).numpy()[0]

    if probabilities.shape != (10,):
        raise ValueError("Expected ten output probabilities.")

    predicted_digit = int(np.argmax(probabilities))

    confidence = float(probabilities[predicted_digit])

    return {
        "predicted_digit": predicted_digit,
        "confidence": confidence,
        "probabilities": {
            str(index): float(probability)
            for index, probability in enumerate(probabilities)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--index",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    model = tf.keras.models.load_model(
        args.model,
        compile=False,
        safe_mode=True,
    )

    _, (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    if not 0 <= args.index < len(x_test):
        raise ValueError("Invalid test image index.")

    result = predict_digit(
        model,
        x_test[args.index],
    )

    print(f"Actual digit: {y_test[args.index]}")

    print(f"Predicted digit: {result['predicted_digit']}")

    print(f"Confidence: {result['confidence']:.4%}")

    print("\nClass probabilities")

    for digit, probability in result["probabilities"].items():
        print(f"Digit {digit}: {probability:.6%}")
