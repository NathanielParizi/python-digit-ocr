"""Classify one handwritten digit per image."""
import argparse

import numpy as np
from PIL import Image, ImageOps
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


def train():
    pixels, labels = load_digits(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        pixels / 16.0, labels, test_size=0.2, stratify=labels, random_state=42
    )
    network = MLPClassifier(
        hidden_layer_sizes=(64,), activation="relu", solver="adam",
        learning_rate_init=0.005, max_iter=400, random_state=42
    )
    network.fit(train_x, train_y)
    return network, test_x, test_y


def prepare(image):
    gray = ImageOps.grayscale(image)
    pixels = np.asarray(gray)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    if np.median(border) > 127:
        gray = ImageOps.invert(gray)
    gray = ImageOps.autocontrast(gray)
    box = gray.point(lambda p: 255 if p > 40 else 0).getbbox()
    if box is None:
        raise ValueError("No digit found")
    glyph = ImageOps.contain(gray.crop(box), (6, 8), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (8, 8))
    canvas.paste(glyph, ((8 - glyph.width) // 2, (8 - glyph.height) // 2))
    return np.asarray(canvas).reshape(1, 64) / 255.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Single digit on a plain background")
    args = parser.parse_args()
    network, test_x, test_y = train()
    print(f"Held-out accuracy: {network.score(test_x, test_y):.2%}")
    if args.image:
        try:
            with Image.open(args.image) as image:
                features = prepare(image)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        print(f"Digit: {network.predict(features)[0]}")


if __name__ == "__main__":
    main()
