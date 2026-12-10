import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from predict_local import main


class PredictorTests(unittest.TestCase):
    def test_help_and_missing_model_work_without_tensorflow(self):
        result = subprocess.run([sys.executable, "predict_local.py", "--help"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        self.assertIn("--no-display", result.stdout)
        result = subprocess.run(
            [sys.executable, "predict_local.py", "--model", "this-model-does-not-exist.h5"],
            capture_output=True, text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No model file found", result.stderr)

    def invoke(self, score, *, valid_image=True):
        seen = []
        def predict(batch, verbose):
            seen.append((batch.shape, batch[0, 0, 0].tolist(), verbose))
            return score

        def load_model(path, compile):
            self.assertEqual(path.name, "trusted fixture.h5")
            self.assertFalse(compile)
            return SimpleNamespace(predict=predict)

        tf = SimpleNamespace(keras=SimpleNamespace(models=SimpleNamespace(load_model=load_model)))
        with tempfile.TemporaryDirectory() as cwd:
            image = Path(cwd) / "synthétic image.png"
            if valid_image:
                ok, png = cv2.imencode(".png", np.full((3, 2, 3), [13, 29, 223], dtype=np.uint8))
                self.assertTrue(ok)
                image.write_bytes(png.tobytes())
            else:
                image.write_bytes(b"not an image")
            weights = Path(cwd) / "trusted fixture.h5"
            weights.touch()
            stdout, stderr = io.StringIO(), io.StringIO()
            with patch.dict(sys.modules, {"tensorflow": tf}), redirect_stdout(stdout), redirect_stderr(stderr):
                status = main([str(image), "--model", str(weights), "--no-display"])
            return status, stdout.getvalue(), stderr.getvalue(), seen

    def test_synthetic_png_reaches_model_as_rgb_224_without_rescaling(self):
        status, out, _, seen = self.invoke([[0.75]])
        self.assertEqual(status, 0)
        self.assertIn("Real Probability : 75.00%", out)
        self.assertEqual(seen, [((1, 224, 224, 3), [223, 29, 13], 0)])

    def test_invalid_model_output_is_not_presented_as_a_prediction(self):
        for score in ([[float("nan")]], [[0.25, 0.75]], [[2.0]]):
            with self.subTest(score=score):
                status, out, err, _ = self.invoke(score)
                self.assertEqual(status, 1)
                self.assertNotIn("Final Decision", out)
                self.assertIn("score", err)

    def test_malformed_image_does_not_reach_model(self):
        status, _, err, seen = self.invoke([[0.5]], valid_image=False)
        self.assertEqual(status, 1)
        self.assertIn("Could not decode", err)
        self.assertEqual(seen, [])
