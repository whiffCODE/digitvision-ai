import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)

from src.config import (
    configure_reproducibility,
    create_run_directory,
)
from src.inspect_model import calculate_hash


def prepare_test_input(
    images: np.ndarray,
    model: tf.keras.Model,
    scale: str,
) -> np.ndarray:
    images = images.astype(np.float32)

    if scale == "unit":
        images /= 255.0

    shape = tuple(model.input_shape[1:])

    if shape == (28, 28, 1):
        return images[..., np.newaxis]

    if shape == (28, 28):
        return images

    if shape == (784,):
        return images.reshape(-1, 784)

    raise ValueError(f"Unsupported input shape: {shape}")


def measure_inference_time(
    model: tf.keras.Model,
    images: np.ndarray,
    iterations: int = 100,
) -> float:
    sample = tf.convert_to_tensor(images[:1])

    for _ in range(5):
        model(sample, training=False).numpy()

    start = time.perf_counter()

    for _ in range(iterations):
        model(sample, training=False).numpy()

    elapsed = time.perf_counter() - start

    return elapsed * 1000 / iterations


def evaluate_model(
    model_path: Path,
    scale: str,
) -> None:
    configure_reproducibility()

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    output_dir = create_run_directory("evaluation")

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=True,
    )

    if tuple(model.output_shape[1:]) != (10,):
        raise ValueError("Expected ten output probabilities.")

    _, (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_test = prepare_test_input(
        x_test,
        model,
        scale,
    )

    probabilities = model.predict(
        x_test,
        batch_size=128,
        verbose=1,
    )

    if (
        not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
        or not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-5,
        )
    ):
        raise ValueError("Expected valid softmax probabilities.")

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    losses = tf.keras.losses.sparse_categorical_crossentropy(
        y_test,
        probabilities,
    )

    test_loss = float(tf.reduce_mean(losses))

    report = classification_report(
        y_test,
        predictions,
        labels=list(range(10)),
        output_dict=True,
        zero_division=0,
    )

    report_text = classification_report(
        y_test,
        predictions,
        labels=list(range(10)),
        digits=6,
        zero_division=0,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=list(range(10)),
    )

    inference_ms = measure_inference_time(
        model,
        x_test,
    )

    metrics = {
        "model": model_path.name,
        "sha256": calculate_hash(model_path),
        "evaluated_at": datetime.now(UTC).isoformat(),
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "dataset": "MNIST official test set",
        "test_samples": len(y_test),
        "input_scale": scale,
        "accuracy": float(report["accuracy"]),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "test_loss": test_loss,
        "mean_inference_ms": inference_ms,
        "correct_predictions": int(np.sum(predictions == y_test)),
        "incorrect_predictions": int(np.sum(predictions != y_test)),
    }

    with (output_dir / "metrics.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    with (output_dir / "classification_report.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    (output_dir / "classification_report.txt").write_text(
        report_text,
        encoding="utf-8",
    )

    np.savetxt(
        output_dir / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
    )

    fig, axis = plt.subplots(figsize=(10, 9))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=list(range(10)),
    )

    display.plot(
        cmap="Blues",
        ax=axis,
        values_format="d",
        colorbar=False,
    )

    axis.set_title("DigitVision AI — Confusion Matrix")

    fig.tight_layout()

    fig.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200,
    )

    plt.close(fig)

    print("\n========== MODEL EVALUATION ==========")

    print(f"Accuracy: {metrics['accuracy']:.4%}")

    print(f"Precision: {metrics['macro_precision']:.4%}")

    print(f"Recall: {metrics['macro_recall']:.4%}")

    print(f"Macro F1: {metrics['macro_f1']:.4%}")

    print(f"Test loss: {test_loss:.6f}")

    print(f"Inference time: {inference_ms:.4f} ms")

    print(f"Correct predictions: {metrics['correct_predictions']}")

    print(f"Incorrect predictions: {metrics['incorrect_predictions']}")

    print("\nClassification report")
    print(report_text)

    print(f"Reports saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--scale",
        choices=["raw", "unit"],
        required=True,
    )

    args = parser.parse_args()

    evaluate_model(
        args.model,
        args.scale,
    )
