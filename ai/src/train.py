import argparse
import json
from datetime import UTC, datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EPOCHS,
    INPUT_SHAPE,
    LEARNING_RATE,
    MODEL_NAME,
    MODEL_VERSION,
    SEED,
    configure_reproducibility,
    create_run_directory,
)
from src.data_loader import load_dataset, save_sample_images
from src.inspect_model import calculate_hash
from src.model import build_model
from src.preprocessing import prepare_images


def save_training_graphs(history, output_dir):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 5),
    )

    epochs = range(
        1,
        len(history["accuracy"]) + 1,
    )

    axes[0].plot(
        epochs,
        history["accuracy"],
        label="Training",
    )

    axes[0].plot(
        epochs,
        history["val_accuracy"],
        label="Validation",
    )

    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs,
        history["loss"],
        label="Training",
    )

    axes[1].plot(
        epochs,
        history["val_loss"],
        label="Validation",
    )

    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_dir / "training_curves.png",
        dpi=180,
    )

    plt.close(fig)


def train_model(
    epochs: int,
    use_augmentation: bool,
) -> None:
    if epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    configure_reproducibility()

    output_dir = create_run_directory("training")

    print(f"Run directory: {output_dir}")

    (x_train, y_train), (x_val, y_val), _ = load_dataset()

    save_sample_images(
        x_train,
        y_train,
        output_dir / "mnist_samples.png",
    )

    x_train = prepare_images(x_train)
    x_val = prepare_images(x_val)

    model = build_model(use_augmentation=use_augmentation)

    model.summary()

    model_path = output_dir / f"{MODEL_NAME}_{MODEL_VERSION}.keras"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(str(output_dir / "training_log.csv")),
        tf.keras.callbacks.TerminateOnNaN(),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    if not model_path.is_file():
        raise RuntimeError("No valid model checkpoint was created.")

    history_data = history.history

    best_epoch = int(np.argmin(history_data["val_loss"]))

    best_model = tf.keras.models.load_model(
        model_path,
        compile=False,
    )

    sample_output = best_model(
        x_val[:1],
        training=False,
    ).numpy()

    if sample_output.shape != (1, 10):
        raise RuntimeError("Saved model verification failed.")

    metadata = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
        "dataset": "MNIST",
        "training_samples": len(y_train),
        "validation_samples": len(y_val),
        "input_shape": list(INPUT_SHAPE),
        "pixel_range": [0, 255],
        "normalization": "Internal Rescaling(1/255)",
        "augmentation": use_augmentation,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "loss": "sparse_categorical_crossentropy",
        "batch_size": BATCH_SIZE,
        "maximum_epochs": epochs,
        "completed_epochs": len(history_data["loss"]),
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "best_epoch": best_epoch + 1,
        "best_validation_loss": float(history_data["val_loss"][best_epoch]),
        "best_validation_accuracy": float(history_data["val_accuracy"][best_epoch]),
        "seed": SEED,
        "parameters": best_model.count_params(),
        "artifact": model_path.name,
        "sha256": calculate_hash(model_path),
    }

    with (output_dir / "metadata.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    with (output_dir / "history.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(history_data, file, indent=4)

    (output_dir / "architecture.json").write_text(
        best_model.to_json(),
        encoding="utf-8",
    )

    save_training_graphs(
        history_data,
        output_dir,
    )

    print("\nTraining completed successfully.")

    print(f"Model saved: {model_path}")

    print(f"Best epoch: {best_epoch + 1}")

    print(f"Best validation accuracy: {metadata['best_validation_accuracy']:.4%}")

    print(f"Best validation loss: {metadata['best_validation_loss']:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--augment",
        action="store_true",
    )

    args = parser.parse_args()

    train_model(
        epochs=args.epochs,
        use_augmentation=args.augment,
    )
