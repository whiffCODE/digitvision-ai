import argparse
import hashlib
import shutil
from datetime import UTC, datetime
from pathlib import Path

import tensorflow as tf

from src.config import BACKUPS_DIR


def calculate_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(
            file,
            "sha256",
        ).hexdigest()


def inspect_model(path: Path) -> None:
    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Model does not exist: {path}")

    if path.suffix.lower() not in {".keras", ".h5", ".hdf5"}:
        raise ValueError("Expected a complete Keras model file.")

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    backup_dir = BACKUPS_DIR / timestamp

    backup_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    backup_path = backup_dir / path.name

    shutil.copy2(path, backup_path)

    original_hash = calculate_hash(path)
    backup_hash = calculate_hash(backup_path)

    if original_hash != backup_hash:
        raise RuntimeError("Backup verification failed.")

    print(f"Original model: {path}")
    print(f"Backup: {backup_path}")
    print(f"SHA-256: {original_hash}")
    print("Backup verified successfully.")

    model = tf.keras.models.load_model(
        path,
        compile=False,
        safe_mode=True,
    )

    print("\nModel information")
    print(f"TensorFlow runtime: {tf.__version__}")
    print(f"Keras runtime: {tf.keras.__version__}")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    print(f"Parameters: {model.count_params()}")

    model.summary()

    print("\nLayer details")

    for layer in model.layers:
        print(f"{layer.name}: {layer.__class__.__name__}")

        if isinstance(
            layer,
            tf.keras.layers.Rescaling,
        ):
            print(f"Scale: {layer.scale}")
            print(f"Offset: {layer.offset}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    inspect_model(args.model)
