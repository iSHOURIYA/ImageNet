import argparse
import csv
import pickle
from collections import defaultdict

import torch
from nltk.translate.bleu_score import corpus_bleu

from .feature_dataset import read_captions, read_image_list
from .model import FeatureCaptionModel
from .vocabulary import Vocabulary


def load_model(path, device):
    checkpoint = torch.load(path, map_location=device)
    vocab = Vocabulary()
    vocab.itos = checkpoint["vocab"]
    vocab.stoi = {word: i for i, word in enumerate(vocab.itos)}
    args = checkpoint["args"]
    model = FeatureCaptionModel(len(vocab), args["feature_size"], args["embed_size"], args["hidden_size"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, vocab


def rouge_l(reference, hypothesis):
    table = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for i, ref_word in enumerate(reference, 1):
        for j, hyp_word in enumerate(hypothesis, 1):
            table[i][j] = table[i - 1][j - 1] + 1 if ref_word == hyp_word else max(table[i - 1][j], table[i][j - 1])
    lcs = table[-1][-1]
    return lcs / len(reference) if reference else 0.0


@torch.no_grad()
def generate(model, vocab, feature, device):
    feature = torch.as_tensor(feature, dtype=torch.float32, device=device).unsqueeze(0)
    ids = model.decoder.generate(model.encoder(feature), vocab.stoi["<start>"], vocab.stoi["<end>"])[0]
    return vocab.decode(ids.tolist()).split()


def main(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, vocab = load_model(args.checkpoint, device)
    with open(args.features, "rb") as file:
        features = pickle.load(file)
    images = [image for image in read_image_list(args.images) if image in features]
    grouped = defaultdict(list)
    for image, caption in read_captions(args.captions, images):
        grouped[image].append(caption.lower().split())
    references, hypotheses, rouge_scores = [], [], []
    for image in images:
        hypothesis = generate(model, vocab, features[image], device)
        refs = grouped[image]
        references.append(refs)
        hypotheses.append(hypothesis)
        rouge_scores.append(max(rouge_l(ref, hypothesis) for ref in refs))
    print(f"test images: {len(hypotheses)}")
    print(f"BLEU-4: {corpus_bleu(references, hypotheses):.4f}")
    print(f"ROUGE-L: {sum(rouge_scores) / len(rouge_scores):.4f}")
    for image in images[:5]:
        print(f"{image}: {' '.join(generate(model, vocab, features[image], device))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/features_best.pt")
    parser.add_argument("--captions", default="archive/Flickr8k.token.txt")
    parser.add_argument("--images", default="archive/Flickr_8k.testImages.txt")
    parser.add_argument("--features", default="archive/Pickle/encoded_test_images.pkl")
    parser.add_argument("--device")
    main(parser.parse_args())
