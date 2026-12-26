import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# ============================================================
# IMAGE LOADING AND VALIDATION
# ============================================================


def load_gray(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    if path.stat().st_size > 8_000_000:
        raise ValueError("File exceeds 8 MB")

    with Image.open(
        path,
        formats=["PNG", "JPEG"],
    ) as im:
        if min(im.size) < 8 or im.width * im.height > 8_000_000:
            raise ValueError("Invalid image dimensions")

        rgba = ImageOps.exif_transpose(im).convert("RGBA")

        alpha = rgba.getchannel("A")

        if alpha.getextrema()[0] == 0:
            ink = np.asarray(rgba.convert("L"))[np.asarray(alpha) > 127]

            if ink.size == 0:
                raise ValueError("Empty canvas")

            bg = "black" if np.median(ink) > 127 else "white"

        else:
            bg = "white"

        base = Image.new(
            "RGBA",
            rgba.size,
            bg,
        )

        return np.array(
            Image.alpha_composite(
                base,
                rgba,
            ).convert("L")
        )


# ============================================================
# DIGIT RESIZING AND CENTERING
# ============================================================


def center(roi):
    h, w = roi.shape

    scale = 20 / max(h, w)

    size = (
        max(1, round(w * scale)),
        max(1, round(h * scale)),
    )

    small = cv2.resize(
        roi,
        size,
        interpolation=cv2.INTER_AREA,
    )

    m = cv2.moments(small)

    if not m["m00"]:
        raise ValueError("Empty digit")

    x = round(13.5 - m["m10"] / m["m00"])

    y = round(13.5 - m["m01"] / m["m00"])

    x = max(
        0,
        min(x, 28 - size[0]),
    )

    y = max(
        0,
        min(y, 28 - size[1]),
    )

    digit = np.zeros(
        (28, 28),
        dtype=np.uint8,
    )

    digit[
        y : y + size[1],
        x : x + size[0],
    ] = small

    return digit


# ============================================================
# MNIST GRID SEGMENTATION
# ============================================================


def segment_mnist_grid(gray, expected=None):
    """
    Segment horizontally concatenated MNIST images.

    Each digit occupies exactly 28 x 28 pixels.
    """

    height, width = gray.shape

    if height != 28 or width % 28:
        raise ValueError("Expected a 28-pixel-high strip of 28x28 digits")

    count = width // 28

    if not 1 <= count <= 32:
        raise ValueError("Expected 1 to 32 digits")

    if expected is not None and count != expected:
        raise ValueError(f"Expected {expected} digits, found {count}")

    # Correct background polarity
    if np.median(gray[[0, -1], :]) > 127:
        gray = cv2.bitwise_not(gray)

    # Split into individual 28x28 images
    tiles = np.stack(np.hsplit(gray, count))

    # Check for blank cells
    if np.any(
        np.ptp(
            tiles,
            axis=(1, 2),
        )
        < 20
    ):
        raise ValueError("Blank or low-contrast grid cell")

    boxes = [(28 * i, 0, 28, 28) for i in range(count)]

    batch = tiles[..., None].astype(np.float32)

    return batch, boxes


# ============================================================
# REAL-WORLD HANDWRITING SEGMENTATION
# ============================================================


def segment(gray, expected=None):
    """
    Segment handwritten digits using connected components.
    """

    # Gaussian noise reduction
    blur = cv2.GaussianBlur(
        gray,
        (3, 3),
        0,
    )

    if np.ptp(blur) < 20:
        raise ValueError("Blank or low-contrast image")

    # Otsu thresholding
    _, mask = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    # Detect background polarity
    border = np.concatenate(
        [
            mask[0],
            mask[-1],
            mask[:, 0],
            mask[:, -1],
        ]
    )

    if np.median(border) > 127:
        mask = cv2.bitwise_not(mask)

    # Connected component analysis
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    if len(stats) == 1:
        raise ValueError("No foreground")

    # Filter small noise components
    minimum = max(
        6,
        stats[1:, 4].max() * 0.025,
    )

    parts = sorted(
        (
            int(x),
            int(y),
            int(w),
            int(h),
            i,
        )
        for i, (x, y, w, h, area) in enumerate(stats[1:], 1)
        if area >= minimum and h >= 5
    )

    # Merge disconnected strokes
    groups = []

    for x, y, w, h, i in parts:
        if groups:
            a, b, u, v, ids = groups[-1]

            overlap = min(a + u, x + w) - x

            gap = max(y, b) - min(y + h, b + v)

            should_merge = (
                overlap >= 0.5 * min(u, w)
                and min(h, v) <= 0.45 * max(h, v)
                and -0.5 * min(h, v) <= gap <= 0.2 * max(h, v)
            )

            if should_merge:
                top = min(y, b)

                groups[-1] = (
                    a,
                    top,
                    max(a + u, x + w) - a,
                    max(b + v, y + h) - top,
                    ids + [i],
                )

                continue

        groups.append((x, y, w, h, [i]))

    parts = groups

    # Validate digit count
    if not 1 <= len(parts) <= 32:
        raise ValueError("Expected 1 to 32 visible digits")

    if expected is not None and len(parts) != expected:
        raise ValueError(f"Expected {expected} digits, found {len(parts)}")

    crops = []
    boxes = []

    right = 0

    for x, y, w, h, ids in parts:
        if x < right or w > 1.25 * h:
            raise ValueError("Possible overlap or merged digits")

        right = x + w

        region = np.isin(
            labels[
                y : y + h,
                x : x + w,
            ],
            ids,
        )

        crop = region.astype(np.uint8) * 255

        crops.append(center(crop))

        boxes.append((x, y, w, h))

    batch = np.stack(crops)[..., None].astype(np.float32)

    return batch, boxes


# ============================================================
# CNN RECOGNITION
# ============================================================


def recognize(model, batch):
    if model.input_shape[1:] != (28, 28, 1) or model.output_shape[1:] != (10,):
        raise ValueError("Incompatible CNN")

    probabilities = model(
        batch,
        training=False,
    ).numpy()

    if not (
        np.all((probabilities >= 0) & (probabilities <= 1))
        and np.allclose(
            probabilities.sum(axis=1),
            1,
            atol=1e-5,
        )
    ):
        raise ValueError("Expected softmax probabilities")

    predicted_digits = probabilities.argmax(axis=1)

    # Preserve leading zeros
    sequence = "".join(map(str, predicted_digits))

    confidences = probabilities.max(axis=1).tolist()

    return sequence, confidences


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=("DigitVision AI handwritten digit segmentation and recognition")
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Input image path",
    )

    parser.add_argument(
        "--expected",
        type=int,
        help="Expected number of digits",
    )

    parser.add_argument(
        "--model",
        type=Path,
        help="Path to trained Keras model",
    )

    parser.add_argument(
        "--preview",
        type=Path,
        help="Output segmentation preview",
    )

    parser.add_argument(
        "--mnist-grid",
        action="store_true",
        help="Use fixed 28x28 MNIST grid segmentation",
    )

    args = parser.parse_args()

    try:
        gray = load_gray(args.image)

        # Select segmentation method
        if args.mnist_grid:
            print("Segmentation mode: MNIST Grid")

            batch, boxes = segment_mnist_grid(
                gray,
                args.expected,
            )

        else:
            print("Segmentation mode: Connected Components")

            batch, boxes = segment(
                gray,
                args.expected,
            )

        print(f"Detected digits: {len(boxes)}")

        print(f"Batch shape: {batch.shape}")

        print(
            "Boxes (x, y, width, height):",
            boxes,
        )

        # Save segmented image preview
        if args.preview:
            args.preview.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            with args.preview.open("xb") as file:
                preview = np.hstack(batch[..., 0]).astype(np.uint8)

                Image.fromarray(preview).save(
                    file,
                    "PNG",
                )

            print(f"Preview saved: {args.preview}")

        # Load CNN and recognize digits
        if args.model:
            from tensorflow import keras

            if not args.model.is_file():
                raise FileNotFoundError(f"Model not found: {args.model}")

            cnn = keras.models.load_model(
                args.model,
                compile=False,
                safe_mode=True,
            )

            sequence, scores = recognize(
                cnn,
                batch,
            )

            print("\n========== PREDICTION ==========")

            print(f"Sequence: {sequence}")

            print(
                "Per-digit confidence:",
                [round(value, 4) for value in scores],
            )

            print("\nIndividual predictions")

            for index, (digit, confidence) in enumerate(
                zip(sequence, scores, strict=True),
                start=1,
            ):
                print(
                    f"Position {index}: Digit = {digit}, Confidence = {confidence:.2%}"
                )

    except (
        OSError,
        ValueError,
        cv2.error,
        Image.DecompressionBombError,
    ) as exc:
        parser.error(str(exc))
