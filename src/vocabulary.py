import re
from collections import Counter


SPECIAL_TOKENS = ["<pad>", "<start>", "<end>", "<unk>"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


class Vocabulary:
    def __init__(self, min_freq: int = 2):
        self.itos = list(SPECIAL_TOKENS)
        self.stoi = {token: i for i, token in enumerate(self.itos)}
        self.min_freq = min_freq

    def build(self, captions: list[str]) -> None:
        counts = Counter(token for caption in captions for token in tokenize(caption))
        for token in sorted(counts):
            if counts[token] >= self.min_freq and token not in self.stoi:
                self.stoi[token] = len(self.itos)
                self.itos.append(token)

    def encode(self, caption: str) -> list[int]:
        tokens = ["<start>"] + tokenize(caption) + ["<end>"]
        return [self.stoi.get(token, self.stoi["<unk>"]) for token in tokens]

    def decode(self, ids: list[int]) -> str:
        words = []
        for index in ids:
            token = self.itos[index]
            if token == "<end>":
                break
            if token not in SPECIAL_TOKENS:
                words.append(token)
        return " ".join(words)

    def __len__(self) -> int:
        return len(self.itos)
