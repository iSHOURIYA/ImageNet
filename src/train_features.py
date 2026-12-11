import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .feature_dataset import FeatureCaptionDataset, collate_fn, read_captions, read_image_list
from .model import FeatureCaptionModel
from .vocabulary import Vocabulary


def build_vocab(caption_path, image_list_path, min_freq):
    images = read_image_list(image_list_path)
    rows = read_captions(caption_path, images)
    vocab = Vocabulary(min_freq)
    vocab.build([caption for _, caption in rows])
    return vocab


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    for features, captions in tqdm(loader, leave=False):
        features, captions = features.to(device), captions.to(device)
        with torch.set_grad_enabled(training):
            logits = model(features, captions)
            loss = criterion(logits.reshape(-1, logits.size(-1)), captions[:, 1:].reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
        total += loss.item()
    return total / len(loader)


def main(args):
    random.seed(7)
    torch.manual_seed(7)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = build_vocab(args.captions, args.train_images, args.min_freq)
    full = FeatureCaptionDataset(args.train_features, args.captions, args.train_images, vocab)
    indices = list(range(len(full)))
    random.shuffle(indices)
    split = int(len(indices) * 0.9)
    train_set, val_set = Subset(full, indices[:split]), Subset(full, indices[split:])
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
    model = FeatureCaptionModel(len(vocab), args.feature_size, args.embed_size, args.hidden_size).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = run_epoch(model, val_loader, criterion, None, device)
        print(f"epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "vocab": vocab.itos, "args": vars(args)}, Path(args.output) / "features_best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an LSTM decoder on precomputed Flickr8k CNN features")
    parser.add_argument("--archive", default="archive")
    parser.add_argument("--captions", default="archive/Flickr8k.token.txt")
    parser.add_argument("--train-images", default="archive/Flickr_8k.trainImages.txt")
    parser.add_argument("--train-features", default="archive/Pickle/encoded_train_images.pkl")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--feature-size", type=int, default=2048)
    parser.add_argument("--embed-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--device")
    main(parser.parse_args())
