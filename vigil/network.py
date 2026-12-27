"""CPU tabular network with a learned embedding for each category field."""

import numpy as np
import torch
from torch import nn


class EmbeddingNetwork(nn.Module):
    def __init__(self, cardinalities, numeric_count):
        super().__init__()
        widths = [min(32, max(2, round(size**0.25 * 2))) for size in cardinalities]
        self.embeddings = nn.ModuleList(
            nn.Embedding(size, width) for size, width in zip(cardinalities, widths)
        )
        self.layers = nn.Sequential(
            nn.Linear(numeric_count + sum(widths), 96),
            nn.LayerNorm(96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 1),
        )

    def forward(self, numeric, categories):
        embeddings = [
            embedding(categories[:, index])
            for index, embedding in enumerate(self.embeddings)
        ]
        return self.layers(torch.cat([numeric, *embeddings], dim=1)).squeeze(1)


def fit_network(numeric, categories, labels, cardinalities, seed, epochs=8, batch_size=2048):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = EmbeddingNetwork(cardinalities, numeric.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    objective = nn.BCEWithLogitsLoss()
    targets = np.asarray(labels, dtype=np.float32)

    model.train()
    for _ in range(epochs):
        permutation = rng.permutation(len(targets))
        for start in range(0, len(targets), batch_size):
            indices = permutation[start:start + batch_size]
            logits = model(
                torch.from_numpy(numeric[indices]),
                torch.from_numpy(categories[indices]),
            )
            loss = objective(logits, torch.from_numpy(targets[indices]))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


@torch.inference_mode()
def predict_network(model, numeric, categories, batch_size=4096):
    probabilities = np.empty(len(numeric), dtype=np.float64)
    for start in range(0, len(numeric), batch_size):
        batch = slice(start, start + batch_size)
        logits = model(torch.from_numpy(numeric[batch]), torch.from_numpy(categories[batch]))
        probabilities[batch] = logits.sigmoid().numpy()
    return probabilities
