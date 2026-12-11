import csv
from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision import transforms

from .vocabulary import Vocabulary


class CaptionDataset(Dataset):
    def __init__(self, csv_path: str, image_dir: str, split: str, vocabulary: Vocabulary, transform=None, max_images=None):
        self.image_dir = Path(image_dir)
        self.vocabulary = vocabulary
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        with open(csv_path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        self.rows = [row for row in rows if row["split"] == split]
        if max_images:
            image_names = list(dict.fromkeys(row["image"] for row in self.rows))[:max_images]
            self.rows = [row for row in self.rows if row["image"] in image_names]
        if not self.rows:
            raise ValueError(f"No rows found for split={split!r} in {csv_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = Image.open(self.image_dir / row["image"]).convert("RGB")
        return self.transform(image), torch.tensor(self.vocabulary.encode(row["caption"]), dtype=torch.long)


def collate_fn(batch):
    images, captions = zip(*batch)
    return torch.stack(images), pad_sequence(captions, batch_first=True, padding_value=0)
