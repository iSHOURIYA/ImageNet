import pickle
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .vocabulary import Vocabulary


def read_image_list(path):
    with open(path, encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def read_captions(path, allowed_images):
    allowed = set(allowed_images)
    rows = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            image_tag, caption = line.rstrip().split("\t", 1)
            image = image_tag.split("#", 1)[0]
            if image in allowed:
                rows.append((image, caption))
    return rows


class FeatureCaptionDataset(Dataset):
    def __init__(self, feature_path, caption_path, image_list_path, vocabulary):
        with open(feature_path, "rb") as file:
            self.features = pickle.load(file)
        images = [image for image in read_image_list(image_list_path) if image in self.features]
        self.rows = read_captions(caption_path, images)
        self.vocabulary = vocabulary
        if not self.rows:
            raise ValueError(f"No matching captions/features found for {image_list_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image, caption = self.rows[index]
        feature = torch.as_tensor(self.features[image], dtype=torch.float32)
        tokens = torch.tensor(self.vocabulary.encode(caption), dtype=torch.long)
        return feature, tokens


def collate_fn(batch):
    features, captions = zip(*batch)
    return torch.stack(features), pad_sequence(captions, batch_first=True, padding_value=0)
