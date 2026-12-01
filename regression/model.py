"""Image-only spin and inclination regressors and their training protocol."""

import os
import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def epoch_learning_rate(epoch, peak, schedule):
    if schedule == "constant":
        return peak
    if schedule == "step":
        return peak * (.2 ** sum(epoch > boundary for boundary in (25, 65, 140)))
    if schedule == "cosine":
        progress = min((epoch - 1) / 119, 1)
        return peak * (.02 + .98 * (1 + math.cos(math.pi * progress)) / 2)
    if schedule == "warm_cosine":
        if epoch <= 5:
            return peak * (0.2 + 0.8 * (epoch - 1) / 4)
        progress = min((epoch - 5) / 115, 1)
        return peak * (.02 + .98 * (1 + math.cos(math.pi * progress)) / 2)
    raise ValueError(f"Unknown learning-rate schedule: {schedule}")


class _ConvStage(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv1 = nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(4, channels_out)
        self.conv2 = nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(4, channels_out)
        self.shortcut = None
        self.relu = nn.ReLU()
        self.pool = nn.AvgPool2d(2)

    def forward(self, images):
        features = self.relu(self.norm1(self.conv1(images)))
        features = self.norm2(self.conv2(features))
        if self.shortcut is not None:
            features = features + self.shortcut(images)
        return self.pool(self.relu(features))


class _DualHeadRegressor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.spin = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))
        self.inclination = nn.Sequential(nn.Linear(64, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, images):
        features = self.encoder(images)
        return torch.cat((self.spin(features), self.inclination(features)), dim=1)


def build_model(architecture):
    """Build an untrained model taking tensors of shape (N, 1, 64, 64)."""
    if architecture == "mlp":
        encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4096, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
        )
    elif architecture in ("cnn", "cnn_shared", "residual"):
        encoder = nn.Sequential(
            _ConvStage(1, 16),
            _ConvStage(16, 32),
            _ConvStage(32, 64),
            # Equivalent to adaptive 4×4 pooling on our 8×8 features, with deterministic CUDA backward.
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(1024, 64),
            nn.ReLU(),
        )
    else:
        raise ValueError(f"Unknown architecture {architecture!r}. Choose cnn, cnn_shared, mlp, or residual.")
    if architecture == "cnn_shared":
        return nn.Sequential(encoder, nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2))
    model = _DualHeadRegressor(encoder)
    if architecture == "residual":
        # Attach shortcuts last so matched seeds initialize every shared layer identically.
        for stage in encoder[:3]:
            stage.shortcut = nn.Conv2d(
                stage.conv1.in_channels, stage.conv1.out_channels, 1, bias=False
            )
    return model


def _image_tensor(images, device):
    array = np.asarray(images, dtype=np.float32)
    if array.ndim != 3 or array.shape[1:] != (64, 64):
        raise ValueError("Images must have shape (N, 64, 64).")
    if not np.isfinite(array).all():
        raise ValueError("Images must contain finite values.")
    return torch.from_numpy(array[:, None].copy(order="C")).to(device)


def _target_array(targets, count):
    array = np.asarray(targets, dtype=np.float64)
    if not count or array.shape != (count, 2) or not np.isfinite(array).all():
        raise ValueError("Targets must have shape (N, 2) and contain finite values with N > 0.")
    return array


@contextmanager
def _deterministic_algorithms(device):
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    previous_enabled = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous_enabled, warn_only=previous_warn_only)
        torch.backends.cudnn.benchmark = previous_benchmark


@dataclass
class FittedRegressor:
    model: nn.Module
    target_mean: np.ndarray
    target_std: np.ndarray
    config: dict
    history: list
    best_epoch: int

    def predict(self, images):
        """Return physical spin and inclination for already scaled images."""
        device = next(self.model.parameters()).device
        image_tensor = _image_tensor(images, device)
        if not len(image_tensor):
            return np.empty((0, 2), dtype=np.float64)
        self.model.eval()
        with _deterministic_algorithms(device), torch.inference_mode():
            outputs = torch.cat([self.model(batch) for batch in image_tensor.split(BATCH_SIZE)])
        return outputs.cpu().numpy() * self.target_std + self.target_mean

    def state_dict(self):
        """Snapshot the fitted state in a CPU-portable torch.save payload."""
        return {
            "model_state": {
                name: value.detach().cpu().clone() for name, value in self.model.state_dict().items()
            },
            "target_mean": self.target_mean.tolist(),
            "target_std": self.target_std.tolist(),
            "config": self.config.copy(),
            "history": [entry.copy() for entry in self.history],
            "best_epoch": self.best_epoch,
        }

    @classmethod
    def from_state_dict(cls, state, *, device="cpu"):
        """Reload predictions from a payload returned by state_dict."""
        with torch.random.fork_rng(devices=[]):
            model = build_model(state["config"]["architecture"])
        model.load_state_dict(state["model_state"])
        return cls(
            model.to(device, dtype=torch.float32).eval(),
            np.asarray(state["target_mean"], dtype=np.float64),
            np.asarray(state["target_std"], dtype=np.float64),
            state["config"].copy(),
            [entry.copy() for entry in state["history"]],
            state["best_epoch"],
        )


def fit(
    architecture,
    train_images,
    train_targets,
    validation_images,
    validation_targets,
    *,
    seed,
    device,
    epochs=150,
    patience=20,
    learning_rate=None,
    weight_decay=None,
    schedule="constant",
):
    """Fit on already scaled images, restoring the first lowest-validation checkpoint."""
    if epochs < 1 or patience < 1:
        raise ValueError("Training requires positive epochs and patience.")
    lr = LEARNING_RATE if learning_rate is None else learning_rate
    decay = WEIGHT_DECAY if weight_decay is None else weight_decay
    if not math.isfinite(lr) or lr < 0 or not math.isfinite(decay) or decay < 0:
        raise ValueError("Learning rate and weight decay must be finite and nonnegative.")
    epoch_learning_rate(1, lr, schedule)
    device = torch.device(device)
    train_x = _image_tensor(train_images, device)
    val_x = _image_tensor(validation_images, device)
    train_targets = _target_array(train_targets, len(train_x))
    val_targets = _target_array(validation_targets, len(val_x))
    mean = train_targets.mean(axis=0)
    std = train_targets.std(axis=0)
    if np.any(std == 0):
        raise ValueError("Both training targets must have nonzero variance.")
    train_y = torch.tensor((train_targets - mean) / std, device=device, dtype=torch.float32)
    val_y = torch.tensor((val_targets - mean) / std, device=device, dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = build_model(architecture)
    model.to(device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay)
    criterion = nn.MSELoss()
    order_generator = torch.Generator().manual_seed(seed)
    history = []
    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    with _deterministic_algorithms(device):
        for epoch in range(1, epochs + 1):
            current_lr = epoch_learning_rate(epoch, lr, schedule)
            optimizer.param_groups[0]["lr"] = current_lr
            model.train()
            train_total = torch.zeros((), device=device)
            order = torch.randperm(len(train_x), generator=order_generator).to(device)
            for batch in order.split(BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(train_x[batch]), train_y[batch])
                loss.backward()
                optimizer.step()
                train_total += loss.detach() * len(batch)

            model.eval()
            with torch.inference_mode():
                val_predictions = torch.cat([model(batch) for batch in val_x.split(BATCH_SIZE)])
                losses = torch.stack((train_total / len(train_x), criterion(val_predictions, val_y)))
                train_loss, val_loss = losses.tolist()
            if not np.isfinite([train_loss, val_loss]).all():
                raise RuntimeError(f"Non-finite loss in epoch {epoch}.")
            history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                            "learning_rate": current_lr})
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = {
                    name: value.detach().clone() for name, value in model.state_dict().items()
                }
            if epoch - best_epoch >= patience:
                break

    model.load_state_dict(best_state)
    config = {
        "architecture": architecture,
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "patience": patience,
        "batch_size": BATCH_SIZE,
        "learning_rate": lr,
        "weight_decay": decay,
        "schedule": schedule,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    return FittedRegressor(model.eval(), mean, std, config, history, best_epoch)
