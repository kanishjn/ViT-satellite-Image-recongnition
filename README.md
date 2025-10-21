# Vision Transformer (ViT) — Satellite Image Classification

This project contains a small Vision Transformer (ViT) implemented in a Jupyter Notebook to classify satellite images into four classes (cloudy, desert, green_area, water). The main workbook is `main.ipynb` and a trained weights file `vit_best.h5` is included.

## Repository layout

- `main.ipynb` — Primary notebook with data loading, ViT model implementation, training, and evaluation.
- `requirements.txt` — Python dependencies used by the notebook.
- `vit_best.h5` — Saved model weights produced by `ModelCheckpoint`.

## Project summary

The notebook builds a compact Vision Transformer from scratch:
- Split input images into patches
- Project patches to embeddings and add positional encodings
- Stack Transformer encoder blocks (multi-head self-attention + MLP)
- Pool patch representations and apply an MLP head for classification

The notebook uses TensorFlow / Keras and a small custom `Patches` and `PatchEncoder` layer.

## Dataset

This project expects the dataset downloaded and organized such that `tf.keras.utils.image_dataset_from_directory` can read it (subfolders are class names). The notebook uses a cached local path set by `kagglehub` in the sample:

```
"/Users/kanishjn/.cache/kagglehub/datasets/mahmoudreda55/satellite-image-classification/versions/1/data"
```

If you need to re-download the dataset with `kagglehub`, follow your usual Kaggle authentication flow or download manually and point `path` in the notebook to the dataset folder.

## Requirements and setup

1. Create a Python virtual environment (macOS / zsh):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Open the notebook:

```bash
jupyter lab   # or jupyter notebook
```

3. In the notebook, check/update the `path` variable to point to the dataset folder if necessary.

## How to run (quick)

- Open `main.ipynb` and run cells top-to-bottom.
- The training cell uses callbacks:
  - EarlyStopping (monitor `val_loss`) with restore of best weights
  - ReduceLROnPlateau to lower LR on plateau
  - ModelCheckpoint writes `vit_best.h5` saving the best `val_accuracy`

After training, a sample evaluation and prediction-visualization step in the notebook produces test examples and plots training history.

## Reproducing training from scratch

- Ensure `requirements.txt` is installed and dataset path is correct.
- Adjust hyperparameters in the notebook (image_size, patch_size, transformer_layers, projection_dim, etc.) if required.
- Run the training cell. Training time will depend on hardware (GPU recommended).

## Notes and assumptions

- The notebook assumes image size 180x180 and `patch_size=16`. If you change image size, update `num_patches` and related calculations accordingly.
- A GPU (CUDA-enabled) will greatly speed up training. On macOS without GPU acceleration, training will be slow.
- `kagglehub` was used in the notebook to fetch the dataset; if you prefer not to use it, download the dataset manually and update the `path` variable.

## Troubleshooting

- If `image_dataset_from_directory` fails, confirm the dataset folder structure uses subdirectories named by class and contains image files.
- If memory issues occur, reduce `batch_size` or use a smaller `image_size`/`projection_dim`.

## License

This README is provided under the MIT License; adjust as needed for your project.

---
Small, self-contained ViT example for satellite image classification. See `main.ipynb` for implementation details and to run experiments.
