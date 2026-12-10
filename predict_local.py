"""Local predictor for the notebook's Fake=0, Real=1 sigmoid model."""

import argparse
import math
import sys
from pathlib import Path

MODEL_NAME = "deepfake_detector.h5"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", help="Path to a JPG or PNG. Prompts if omitted.")
    parser.add_argument("--model", type=Path, help="Trusted Keras model (.h5 or .keras).")
    parser.add_argument("--no-display", action="store_true", help="Print results without opening a window.")
    args = parser.parse_args(argv)

    def fail(message):
        print(f"Error: {message}", file=sys.stderr)
        return 1

    candidates = [Path.cwd() / MODEL_NAME, Path.home() / "Downloads" / MODEL_NAME]
    model_path = args.model.expanduser() if args.model else next(
        (candidate for candidate in candidates if candidate.is_file()), None
    )
    if model_path is None or not model_path.is_file():
        return fail("No model file found. Export the trained notebook model and pass --model PATH.")

    image_path = args.image
    if image_path is None:
        try:
            image_path = input("Paste the path to your test image:\n> ").strip().strip("\"'")
        except EOFError:
            return fail("No image path provided.")
    if not image_path or not Path(image_path).expanduser().is_file():
        return fail("The specified image does not exist.")

    try:
        import cv2
        import numpy as np
        import tensorflow as tf
        if not args.no_display:
            import matplotlib.pyplot as plt
    except ImportError as exc:
        return fail(f"Missing dependency {exc.name}. Run pip install -r requirements.txt.")

    try:
        # imdecode also accepts paths with non-ASCII names on Windows.
        encoded = np.frombuffer(Path(image_path).expanduser().read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if bgr is None:
            return fail("Could not decode the image. Use a valid JPG or PNG.")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # EfficientNet includes rescaling: keep the RGB values in [0, 255].
        batch = np.expand_dims(cv2.resize(rgb, (224, 224)), axis=0)
        model = tf.keras.models.load_model(model_path, compile=False)
        output = np.asarray(model.predict(batch, verbose=0))
        if output.shape != (1, 1):
            return fail("Expected one sigmoid score for the supplied image.")
        real_score = float(output[0, 0])
        if not math.isfinite(real_score) or not 0 <= real_score <= 1:
            return fail("The model returned a score outside [0, 1].")
    except Exception as exc:
        return fail(f"Prediction failed: {exc}")

    real, fake = 100 * real_score, 100 * (1 - real_score)
    decision = "REAL" if real_score > 0.5 else "FAKE"
    print("\nPrediction Results:")
    print(f"  Fake Probability : {fake:.2f}%")
    print(f"  Real Probability : {real:.2f}%")
    print(f"  Final Decision   : {decision}")

    if not args.no_display:
        plt.figure(figsize=(6, 6))
        plt.imshow(rgb)
        plt.title(f"Prediction: {decision} (Real: {real:.1f}%, Fake: {fake:.1f}%)")
        plt.axis("off")
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
