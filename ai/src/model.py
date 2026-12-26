import tensorflow as tf
from tensorflow.keras import layers

from src.config import (
    INPUT_SHAPE,
    LEARNING_RATE,
    NUM_CLASSES,
    SEED,
)


def build_model(
    use_augmentation: bool = True,
) -> tf.keras.Model:
    model = tf.keras.Sequential(name="DigitVision_CNN_v1")

    model.add(layers.Input(shape=INPUT_SHAPE))

    model.add(
        layers.Rescaling(
            1.0 / 255.0,
            name="normalization",
        )
    )

    if use_augmentation:
        model.add(
            layers.RandomTranslation(
                height_factor=0.06,
                width_factor=0.06,
                fill_mode="constant",
                seed=SEED,
                name="translation",
            )
        )

    model.add(
        layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            activation="relu",
            name="conv_1",
        )
    )

    model.add(
        layers.MaxPooling2D(
            pool_size=(2, 2),
            name="pool_1",
        )
    )

    model.add(
        layers.Conv2D(
            filters=64,
            kernel_size=(3, 3),
            activation="relu",
            name="conv_2",
        )
    )

    model.add(
        layers.MaxPooling2D(
            pool_size=(2, 2),
            name="pool_2",
        )
    )

    model.add(layers.Flatten(name="flatten"))

    model.add(
        layers.Dense(
            128,
            activation="relu",
            name="dense_1",
        )
    )

    model.add(
        layers.Dropout(
            0.3,
            name="dropout",
        )
    )

    model.add(
        layers.Dense(
            NUM_CLASSES,
            activation="softmax",
            name="predictions",
        )
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    model = build_model()

    model.summary()
