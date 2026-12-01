"""Compact U-Net and matched regression readouts for 64 × 64 images."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .model import BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, _deterministic_algorithms


WIDTHS = (8, 16, 32, 48)


def conv_block(incoming, outgoing):
    return nn.Sequential(
        nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
        nn.GroupNorm(4, outgoing), nn.ReLU(),
        nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
        nn.GroupNorm(4, outgoing), nn.ReLU(),
    )


def readout(channels):
    return nn.Sequential(nn.Linear(channels * 16, 64), nn.ReLU(),
                         nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))


class SeparateReadouts(nn.Module):
    def __init__(self, trunk):
        super().__init__()
        self.trunk = trunk
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))
                                   for _ in range(2))

    def forward(self, pixels):
        features = self.trunk(pixels)
        return torch.cat([head(features) for head in self.heads], dim=1)


class ImagingModel(nn.Module):
    def __init__(self, *, restore, regress):
        super().__init__()
        self.encoder = nn.ModuleList(conv_block(a, b) for a, b in zip((1, *WIDTHS), WIDTHS))
        self.pool = nn.AvgPool2d(2)
        self.regressor = readout(WIDTHS[-1]) if regress else None
        self.decoder = nn.ModuleList(
            nn.ModuleDict({"up": nn.ConvTranspose2d(a, b, 2, stride=2), "conv": conv_block(2 * b, b)})
            for a, b in zip(WIDTHS[:0:-1], WIDTHS[-2::-1])
        ) if restore else None
        self.intensity = nn.Conv2d(WIDTHS[0], 1, 1) if restore else None

    def encode(self, image):
        skips = []
        for stage in self.encoder[:-1]:
            features = stage(image)
            skips.append(features)
            image = self.pool(features)
        return self.encoder[-1](image), skips

    def features(self, bottleneck):
        return self.pool(bottleneck).flatten(1)

    def forward(self, image):
        bottleneck, skips = self.encode(image)
        prediction = self.regressor(self.features(bottleneck)) if self.regressor is not None else None
        restoration = None
        if self.decoder is not None:
            features = bottleneck
            for block, skip in zip(self.decoder, reversed(skips)):
                features = block["conv"](torch.cat((block["up"](features), skip), dim=1))
            restoration = self.intensity(features)
        return prediction, restoration


class FusionModel(ImagingModel):
    """Add a fixed encoder's features to the trainable direct image features."""

    def __init__(self):
        super().__init__(restore=False, regress=False)
        self.regressor = readout(2 * WIDTHS[-1])

    def forward(self, image, latent):
        bottleneck, _ = self.encode(image)
        return self.regressor(torch.cat((self.features(bottleneck), latent), dim=1)), None


def make_model(method, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = (FusionModel() if method.startswith("fusion_") else
                 ImagingModel(restore=method.startswith("joint_") or method == "restore",
                              regress=method != "restore"))
        if method == "joint_01_separate":
            # Replace only the terminal readout after initializing all shared layers.
            model.regressor = SeparateReadouts(model.regressor[:2])
    return model.to(device=device, memory_format=torch.channels_last)


@dataclass
class Fit:
    model: nn.Module
    mean: np.ndarray
    std: np.ndarray
    history: list
    best_epoch: int
    image_power: float


def fit(model, train, validation, targets, clean, *, seed, epochs, patience, reconstruction_weight):
    """Use one deterministically cycled observation per training ID each epoch.

    The supplied partitions are (pixels, simulation indices, flattened latents or None).
    Validation averages every supplied observation, with early stopping on the fitted objective.
    """
    device = clean.device
    train_x, train_ids, train_z = train
    val_x, val_ids, val_z = validation
    train_targets = targets[train_ids.cpu().numpy()]
    mean, std = train_targets.mean(axis=0), train_targets.std(axis=0)
    labels = torch.as_tensor((targets - mean) / std, dtype=torch.float32, device=device)
    image_power = clean[train_ids].square().mean().item()
    clean = clean.contiguous(memory_format=torch.channels_last)
    order = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_loss, best_epoch, history = float("inf"), 0, []

    def losses(x, z, rows):
        prediction, restoration = model(x) if z is None else model(x, z)
        zero = x.new_zeros(())
        parameter = (prediction - labels[rows]).square().mean() if prediction is not None else zero
        image = (restoration - clean[rows]).square().mean() / image_power if restoration is not None else zero
        return torch.stack((parameter + reconstruction_weight * image, parameter, image))

    def inputs(x, indices):
        return x[indices].contiguous(memory_format=torch.channels_last)

    val_x = val_x.flatten(0, 1)
    val_rows = val_ids.repeat(len(val_x) // len(val_ids))
    if val_z is not None:
        val_z = val_z.flatten(0, 1)

    with _deterministic_algorithms(device):
        for epoch in range(1, epochs + 1):
            model.train()
            train_total = torch.zeros(3, device=device)
            for batch in torch.randperm(len(train_ids), generator=order).to(device).split(BATCH_SIZE):
                observations = (batch + epoch - 1) % len(train_x)
                idx = (observations, batch)
                optimizer.zero_grad(set_to_none=True)
                batch_loss = losses(inputs(train_x, idx), None if train_z is None else train_z[idx], train_ids[batch])
                batch_loss[0].backward()
                optimizer.step()
                train_total += batch_loss.detach() * len(batch)
            model.eval()
            val_total = torch.zeros(3, device=device)
            with torch.inference_mode():
                for start in range(0, len(val_x), BATCH_SIZE):
                    block = slice(start, start + BATCH_SIZE)
                    val_total += losses(inputs(val_x, block), None if val_z is None else val_z[block], val_rows[block]) * len(val_rows[block])
            train_loss = (train_total / len(train_ids)).tolist()
            val_loss = (val_total / len(val_rows)).tolist()
            if not np.isfinite(train_loss + val_loss).all():
                raise RuntimeError(f"Non-finite loss in epoch {epoch}.")
            history.append(dict(epoch=epoch, train=train_loss, validation=val_loss))
            if val_loss[0] < best_loss:
                best_loss, best_epoch = val_loss[0], epoch
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            if epoch - best_epoch >= patience:
                break
    model.load_state_dict(best_state)
    return Fit(model, mean, std, history, best_epoch, image_power)


@torch.inference_mode()
def evaluate(model, images, *, latents=None, encode_only=False):
    """Evaluate a fixed observation × simulation tensor in bounded batches."""
    shape = images.shape[:2]
    device = images.device
    batches = images.flatten(0, 1).split(BATCH_SIZE)
    latent_batches = (latents.flatten(0, 1).split(BATCH_SIZE) if latents is not None else [None] * len(batches))
    results = [[], []]
    model.eval()
    with _deterministic_algorithms(device):
        for batch, latent in zip(batches, latent_batches):
            batch = batch.contiguous(memory_format=torch.channels_last)
            if encode_only:
                output = (model.features(model.encode(batch)[0]), None)
            else:
                output = model(batch) if latent is None else model(batch, latent)
            for values, value in zip(results, output):
                if value is not None:
                    values.append(value)
    return tuple(torch.cat(values).unflatten(0, shape) if values else None for values in results)
