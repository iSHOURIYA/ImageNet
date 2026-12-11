import argparse
import csv
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from .model import CaptionModel
from .vocabulary import Vocabulary


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    words = checkpoint["vocab"]
    vocab = Vocabulary()
    vocab.itos = words
    vocab.stoi = {word: i for i, word in enumerate(words)}
    args = checkpoint["args"]
    model = CaptionModel(len(vocab), args["embed_size"], args["hidden_size"], pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, vocab


def caption_image(model, vocab, image_path, device):
    transform = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    ids = model.decoder.generate(model.encoder(image), vocab.stoi["<start>"], vocab.stoi["<end>"])[0]
    return vocab.decode(ids.tolist())


def main(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, vocab = load_model(args.checkpoint, device)
    if args.image:
        print(caption_image(model, vocab, args.image, device))
        return
    from nltk.translate.bleu_score import corpus_bleu
    references, hypotheses = [], []
    with open(args.csv, newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == "test"]
    for row in rows:
        prediction = caption_image(model, vocab, str(Path(args.image_dir) / row["image"]), device)
        references.append([[word for word in row["caption"].lower().split()]])
        hypotheses.append(prediction.split())
    print(f"test images: {len(rows)}")
    print(f"BLEU-1..4: {corpus_bleu(references, hypotheses, weights=(1, 0, 0, 0)):.4f}")
    print(f"BLEU-4: {corpus_bleu(references, hypotheses):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--csv")
    parser.add_argument("--image-dir")
    parser.add_argument("--image")
    parser.add_argument("--device")
    main(parser.parse_args())
