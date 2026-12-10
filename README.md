# Deepfake image detection

An experimental TensorFlow/Keras image classifier using an EfficientNetB0 backbone and a local prediction command. The single sigmoid output represents the training label `Real = 1`; `Fake = 0`. These are model estimates, not proof of authenticity.

## Train and export

1. Install dependencies with `python -m pip install -r requirements.txt`.
2. Open [DFDM_fixed.ipynb](DFDM_fixed.ipynb) in Jupyter or Google Colab. Training downloads the Kaggle dataset and ImageNet backbone weights; GPU time and metrics depend on the environment and dataset. The notebook’s `LAPTOP_MODE` variable is currently unused and does not shorten the run.
3. After training, use a new notebook cell to check the class mapping and export the model:

   ```python
   assert {name.lower(): idx for name, idx in train_data.class_indices.items()} == {"fake": 0, "real": 1}
   model.save("deepfake_detector.h5")
   ```

   No trained weights are bundled. The notebook trains on RGB pixels in the 0–255 range; EfficientNet rescales internally.

## Local prediction

```sh
python predict_local.py "path/to/photo.png" --model "path/to/deepfake_detector.h5" --no-display
```

Load only trusted model files. Omit `--no-display` for the original result window. Omit the image path to use the interactive prompt. Without `--model`, the command uses `deepfake_detector.h5` from the current directory or your home Downloads directory. `python predict_local.py --help` works without TensorFlow.

## Local verification

```sh
python -m unittest discover -s tests -v
```

The tests use generated images and a model stub; they check the CLI and preprocessing without training, a Kaggle account, or a saved model.
