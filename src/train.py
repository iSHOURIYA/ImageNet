import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import CaptionDataset, collate_fn
from .model import CaptionModel
from .vocabulary import Vocabulary


def build_vocab(csv_path, min_freq):
    with open(csv_path, newline="", encoding="utf-8") as file:
        captions = [row["caption"] for row in csv.DictReader(file) if row["split"] == "train"]
    vocab = Vocabulary(min_freq)
    vocab.build(captions)
    return vocab


def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    for images, captions in tqdm(loader, leave=False):
        images, captions = images.to(device), captions.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images, captions)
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
    vocab = build_vocab(args.csv, args.min_freq)
    train_set = CaptionDataset(args.csv, args.image_dir, "train", vocab, max_images=args.max_images)
    val_set = CaptionDataset(args.csv, args.image_dir, "val", vocab, max_images=args.max_images)
    train_loader = DataLoader(train_set, args.batch_size, shuffle=True, num_workers=args.workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, num_workers=args.workers, collate_fn=collate_fn)
    model = CaptionModel(len(vocab), args.embed_size, args.hidden_size, not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = run_epoch(model, val_loader, criterion, None, device)
        print(f"epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}")
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(), "vocab": vocab.itos, "args": vars(args)}, Path(args.output) / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--embed-size", type=int, default=256)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--device")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--max-images", type=int, help="Limit each split for a quick smoke test")
    main(parser.parse_args())
