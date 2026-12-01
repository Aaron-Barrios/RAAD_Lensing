"""Compare matched CNN fits on EHT-style and autoencoder-restored images."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from . import autoencoder, model
from .alignment import alignment, save_arrays, sha256
from .data import SPLIT_NAMES, load_dataset, make_split, write_split
from .run import ROOT, json_write


VIEWS = ("eht", "restored")
AUTOENCODER_SEED = 0


def run_split(dataset, name, out, args):
    out.mkdir(parents=True, exist_ok=False)
    split = make_split(dataset, name)
    write_split(out / "split.csv", dataset, split)
    train, validation, test = (split[key] for key in ("train", "validation", "test"))
    clean, eht = (dataset.images[key] for key in ("clean", "eht"))
    scale = float(np.median(clean[train].max(axis=(1, 2))))
    clean, eht = clean / scale, eht / scale
    settings = dict(epochs=args.cnn_epochs, patience=args.cnn_patience, learning_rate=.001,
                    weight_decay=.0001, schedule="constant")
    specs = [(view, 0) for view in VIEWS]
    keys = alignment(dataset.ids[test], dataset.ids[validation], specs, specs)
    config = dict(split=name, seeds=args.seeds, archive_sha256=dataset.archive_sha256,
                  dataset_sha256=dataset.dataset_sha256, scale=scale, test_specs=specs, validation_specs=specs,
                  cnn_architecture="cnn", cnn_settings=settings, ae_seed=AUTOENCODER_SEED,
                  ae_epochs=args.ae_epochs, ae_patience=args.ae_patience, device=args.device,
                  torch=str(torch.__version__), batch_size=model.BATCH_SIZE,
                  source_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                 ("eht_restoration.py", "autoencoder.py", "model.py", "data.py", "alignment.py")})
    json_write(out / "config.json", config)

    started = monotonic()
    print(f"{name}: fitting EHT to clean U-Net", flush=True)
    ae = autoencoder.make_model("restore", AUTOENCODER_SEED, args.device)

    def tensor(values):
        return torch.as_tensor(values, device=args.device)

    def images(rows):
        return tensor(eht[rows][None, :, None])

    restored = autoencoder.fit(ae, (images(train), tensor(train), None),
                               (images(validation), tensor(validation), None), dataset.targets,
                               tensor(clean[:, None]), seed=AUTOENCODER_SEED, epochs=args.ae_epochs,
                               patience=args.ae_patience, reconstruction_weight=1.)
    meta = dict(seed=AUTOENCODER_SEED, best_epoch=restored.best_epoch, history=restored.history,
                image_power=restored.image_power, parameter_count=sum(p.numel() for p in ae.parameters()))
    torch.save({"model_state": {k: v.cpu() for k, v in ae.state_dict().items()}, **meta}, out / "restorer.pt")
    json_write(out / "restorer.json", meta)
    recovered_train, recovered_val, recovered_test = (
        autoencoder.evaluate(ae, images(rows))[1][0, :, 0].cpu().numpy() for rows in (train, validation, test)
    )
    train_views = (eht[train], recovered_train)
    validation_views = (eht[validation], recovered_val)
    test_views = (eht[test], recovered_test)
    save_arrays(out / "observations.npz", keys, targets=dataset.targets[test],
                validation_targets=dataset.targets[validation], ids=dataset.ids[test],
                inputs=np.stack(test_views), clean=clean[test], grid=dataset.grid[test])
    print(f"{name}: U-Net done in {monotonic() - started:.1f}s (best epoch {restored.best_epoch})", flush=True)

    for seed in args.seeds:
        for view, tr, va in zip(VIEWS, train_views, validation_views):
            started = monotonic()
            fitted = model.fit("cnn", tr, dataset.targets[train], va, dataset.targets[validation],
                               seed=seed, device=args.device, **settings)
            stem = out / f"{view}_{seed}"
            torch.save(fitted.state_dict(), stem.with_suffix(".pt"))
            json_write(stem.with_suffix(".json"), dict(view=view, config=fitted.config, history=fitted.history,
                       best_epoch=fitted.best_epoch))
            save_arrays(stem.with_suffix(".npz"), keys,
                        predictions=np.stack([fitted.predict(values) for values in test_views]),
                        validation_predictions=np.stack([fitted.predict(values) for values in validation_views]))
            print(f"{name} seed {seed} {view}: {monotonic() - started:.1f}s "
                  f"(best epoch {fitted.best_epoch}/{len(fitted.history)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLIT_NAMES, default=SPLIT_NAMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--cnn-epochs", type=int, default=450)
    parser.add_argument("--cnn-patience", type=int, default=145)
    parser.add_argument("--ae-epochs", type=int, default=150)
    parser.add_argument("--ae-patience", type=int, default=30)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if min(args.cnn_epochs, args.cnn_patience, args.ae_epochs, args.ae_patience) < 1:
        parser.error("Epoch caps and patience must be positive.")
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.splits)) != len(args.splits) or
        any(not 0 <= seed < 2**32 for seed in args.seeds)):
        parser.error("Use distinct splits and distinct seeds in [0, 2**32).")
    if any((args.out / name).exists() for name in args.splits):
        parser.error("Choose new output directories for these splits.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    dataset = load_dataset(args.data)
    for name in args.splits:
        run_split(dataset, name, args.out / name, args)


if __name__ == "__main__":
    main()
