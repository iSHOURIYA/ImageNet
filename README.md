# Image Caption Generation (class project)

A small, readable image-captioning project built with PyTorch. The fastest path uses the included precomputed 2048-dimensional CNN features and trains an LSTM text decoder. This avoids downloading the missing Flickr8k JPG files and can run on a CPU.

## 1. Setup

```bash
uv sync
```

## 2. Train from the included archive (recommended)

The supplied archive already contains captions, official splits, and precomputed CNN features:

```text
archive/Flickr8k.token.txt
archive/Flickr_8k.trainImages.txt
archive/Pickle/encoded_train_images.pkl
```

```bash
uv run python -m src.train_features --epochs 10
```

For a very quick run, use `--epochs 2 --batch-size 128`. The training script creates a deterministic 90/10 validation split from the supplied training features.

Evaluate with BLEU-4 and ROUGE-L:

```bash
uv run python -m src.evaluate_features
```

## 3. Upload an image with the desktop GUI

```bash
uv run python -m src.gui
```

Click **Upload image** and choose a JPG or PNG file. The first run may download pretrained InceptionV3 weights used to convert the uploaded image into the same 2048-dimensional feature format as the training archive.

## 4. Optional image-based version

If the original Flickr8k JPG files are later obtained, `scripts/prepare_flickr8k.py` and `src/train.py` provide a ResNet18 image-input version.

## 5. Optional image-input evaluation

```bash
python -m src.evaluate \
  --checkpoint checkpoints/best.pt \
  --csv data/flickr8k/captions.csv \
  --image-dir data/flickr8k/images

python -m src.evaluate \
  --checkpoint checkpoints/best.pt \
  --image data/flickr8k/images/1000268201_693b08cb0e.jpg
```

BLEU is only a rough classroom metric. Also inspect generated captions manually in `outputs/`.

## Project layout

```text
src/vocabulary.py   Tokenization and vocabulary
src/feature_dataset.py  Dataset for the supplied precomputed features
src/model.py            CNN/feature encoder + LSTM decoder
src/train_features.py   Fast training entry point
src/evaluate_features.py BLEU-4 and ROUGE-L evaluation
src/dataset.py           Optional image-file Dataset
src/train.py             Optional image-file training loop
scripts/             Dataset preparation helper
```
