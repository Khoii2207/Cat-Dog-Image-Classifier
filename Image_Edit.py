"""Prepare a dog or cat image for prediction by a CNN model."""

from pathlib import Path

import numpy as np
from PIL import Image


def preprocess_image(image_path, target_size=(224, 224)):
    """Load, resize, normalize, and batch an image.

    Args:
        image_path: Path to the image file.
        target_size: Width and height expected by the model.

    Returns:
        A float32 NumPy array with shape (1, height, width, 3), ready to pass
        to model.predict().
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:
        # RGB ensures every image has three channels, including grayscale images.
        image = image.convert("RGB")
        image = image.resize(target_size, Image.Resampling.LANCZOS)
        image_array = np.asarray(image, dtype=np.float32) / 255.0

    # Add a batch dimension: (height, width, channels) -> (1, height, width, channels)
    return np.expand_dims(image_array, axis=0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert an image into a model-ready NumPy array.")
    parser.add_argument("image", help="Path to the dog or cat image")
    parser.add_argument("--width", type=int, default=224, help="Model input width")
    parser.add_argument("--height", type=int, default=224, help="Model input height")
    args = parser.parse_args()

    model_input = preprocess_image(args.image, (args.width, args.height))
    print(f"Shape: {model_input.shape}")
    print(f"Data type: {model_input.dtype}")
