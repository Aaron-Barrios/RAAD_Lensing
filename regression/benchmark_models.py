"""Run the three handout models on the archived 94-image test split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import autoencoder
from .autoencoder_report import reconstruction_metrics
from .data import load_dataset, make_split
from .eht_hybrid_neural import neural_pair
from .model import BATCH_SIZE, FittedRegressor
from .run import ROOT


class HandoutModels:
    """Load the handout checkpoints. All methods take raw (N, 64, 64) images."""

    def __init__(self, models_dir=ROOT / "models/handout"):
        models_dir = Path(models_dir)
        self.config = json.loads((models_dir / "restoration_config.json").read_text())
        self.scale = self.config["scale"]
        self.seeds = self.config["seeds"]
        self.forward_catalogs = [models_dir / f"neural_forward_{seed}_whitened.npz" for seed in self.seeds]

        state = torch.load(models_dir / "unet.pt", map_location="cpu", weights_only=True)
        self.restorer = autoencoder.make_model("restore", self.config["ae_seed"], "cpu").eval()
        self.restorer.load_state_dict(state["model_state"])
        self.cnn_models = [
            FittedRegressor.from_state_dict(torch.load(models_dir / f"cnn_seed_{seed}.pt",
                                                      map_location="cpu", weights_only=True))
            for seed in self.seeds
        ]

    def restore(self, images):
        """Return (N, 64, 64) recovered images in original intensity units."""
        tensor = torch.as_tensor(images[:, None] / self.scale, dtype=torch.float32)
        with torch.inference_mode():
            restored = torch.cat([self.restorer(batch)[1] for batch in tensor.split(BATCH_SIZE)])
        return restored[:, 0].numpy() * self.scale

    def cnn(self, images):
        """Return (seed, image, target) predictions in spin and degrees."""
        return np.stack([model.predict(images / self.scale) for model in self.cnn_models])

    def neural_forward(self, images):
        """Return (seed, image, target) predictions in spin and degrees."""
        return np.stack([neural_pair(images, None, path)[0] for path in self.forward_catalogs])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Directory containing dataset.zip")
    parser.add_argument("--out", type=Path, required=True, help="New directory for scores and predictions")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory.")

    torch.set_num_threads(1)
    models = HandoutModels()
    data = load_dataset(args.data_dir / "dataset.zip")
    if (data.archive_sha256, data.dataset_sha256) != (
        models.config["archive_sha256"], models.config["dataset_sha256"]
    ):
        raise ValueError("Dataset does not match the archived checkpoints.")
    test = make_split(data, "random")["test"]
    images, clean, targets = data.images["eht"][test], data.images["clean"][test], data.targets[test]
    recovered = models.restore(images)
    cnn_eht, cnn_recovered = models.cnn(images), models.cnn(recovered)
    forward_eht, forward_recovered = models.neural_forward(images), models.neural_forward(recovered)

    scores = {"simulation_count": len(test), "cnn_seeds": models.seeds, "neural_forward_seeds": models.seeds}
    for name, predictions in (("cnn_eht", cnn_eht), ("cnn_recovered", cnn_recovered),
                              ("neural_forward_eht", forward_eht.mean(axis=0)),
                              ("neural_forward_recovered", forward_recovered.mean(axis=0))):
        scores[name] = np.abs(predictions - targets).reshape(-1, 2).mean(axis=0).tolist()
    scores["image_quality"] = {}
    for name, pixels in (("eht", images), ("restored", recovered)):
        metrics = reconstruction_metrics(clean / models.scale, pixels / models.scale)
        scores["image_quality"][name] = [metrics[key].mean() for key in ("psnr_db", "ssim")]

    args.out.mkdir(parents=True)
    np.savez_compressed(args.out / "predictions.npz", ids=data.ids[test], targets=targets,
                        eht=images, clean=clean, recovered=recovered, cnn_seeds=models.seeds,
                        cnn_eht=cnn_eht, cnn_recovered=cnn_recovered, neural_forward_seeds=models.seeds,
                        neural_forward_eht=forward_eht, neural_forward_recovered=forward_recovered)
    summary = json.dumps(scores, indent=2) + "\n"
    (args.out / "scores.json").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
