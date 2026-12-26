from datetime import UTC, datetime
from pathlib import Path

import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = BASE_DIR / "artifacts"
BACKUPS_DIR = BASE_DIR / "backups"

MODEL_NAME = "digitvision_cnn"
MODEL_VERSION = "v1"

IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1

INPUT_SHAPE = (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGE_CHANNELS,
)

NUM_CLASSES = 10

SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 0.001
VALIDATION_SIZE = 5000
EARLY_STOPPING_PATIENCE = 3


def configure_reproducibility() -> None:
    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()


def create_run_directory(prefix: str) -> Path:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")

    directory = ARTIFACTS_DIR / f"{prefix}_{timestamp}"

    directory.mkdir(parents=True, exist_ok=False)

    return directory
