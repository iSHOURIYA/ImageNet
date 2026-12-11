import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class EncoderCNN(nn.Module):
    def __init__(self, embed_size: int, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.projection = nn.Linear(backbone.fc.in_features, embed_size)
        self.norm = nn.LayerNorm(embed_size)
        for parameter in self.features.parameters():
            parameter.requires_grad = False

    def forward(self, images):
        features = self.features(images).flatten(1)
        return self.norm(self.projection(features))


class DecoderLSTM(nn.Module):
    def __init__(self, embed_size: int, hidden_size: int, vocab_size: int, layers: int = 1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.lstm = nn.LSTM(embed_size, hidden_size, layers, batch_first=True)
        self.init_hidden = nn.Linear(embed_size, hidden_size * layers)
        self.init_cell = nn.Linear(embed_size, hidden_size * layers)
        self.output = nn.Linear(hidden_size, vocab_size)
        self.layers = layers
        self.hidden_size = hidden_size

    def forward(self, features, captions):
        h = self.init_hidden(features).view(self.layers, features.size(0), self.hidden_size).contiguous()
        c = self.init_cell(features).view(self.layers, features.size(0), self.hidden_size).contiguous()
        outputs, _ = self.lstm(self.embedding(captions[:, :-1]), (h, c))
        return self.output(outputs)

    @torch.no_grad()
    def generate(self, features, start_id, end_id, max_length=20):
        batch_size = features.size(0)
        h = self.init_hidden(features).view(self.layers, batch_size, self.hidden_size).contiguous()
        c = self.init_cell(features).view(self.layers, batch_size, self.hidden_size).contiguous()
        current = torch.full((batch_size, 1), start_id, dtype=torch.long, device=features.device)
        result = []
        for _ in range(max_length):
            output, (h, c) = self.lstm(self.embedding(current[:, -1:]), (h, c))
            current = torch.cat([current, self.output(output).argmax(-1)], dim=1)
            result.append(current[:, -1])
        return torch.stack(result, dim=1)


class CaptionModel(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, pretrained=True):
        super().__init__()
        self.encoder = EncoderCNN(embed_size, pretrained)
        self.decoder = DecoderLSTM(embed_size, hidden_size, vocab_size)

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)


class FeatureEncoder(nn.Module):
    """Projects precomputed CNN features into the decoder embedding space."""

    def __init__(self, feature_size=2048, embed_size=256):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(feature_size, embed_size),
            nn.ReLU(),
            nn.LayerNorm(embed_size),
        )

    def forward(self, features):
        return self.projection(features)


class FeatureCaptionModel(nn.Module):
    def __init__(self, vocab_size, feature_size=2048, embed_size=256, hidden_size=512):
        super().__init__()
        self.encoder = FeatureEncoder(feature_size, embed_size)
        self.decoder = DecoderLSTM(embed_size, hidden_size, vocab_size)

    def forward(self, features, captions):
        return self.decoder(self.encoder(features), captions)
