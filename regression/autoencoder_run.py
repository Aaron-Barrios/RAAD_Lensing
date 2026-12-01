"""Train and evaluate the restoration and parameter-inference comparisons."""

import argparse
import hashlib
import platform
from pathlib import Path
from time import monotonic

import numpy as np
import scipy
import torch

from Deniz.simple.Blurring.blurring import apply_psf, fwhm_to_sigma_px

from .alignment import alignment, save_arrays
from .autoencoder import WIDTHS, evaluate, fit, make_model
from .data import SPLIT_NAMES, load_dataset, make_split, write_split
from .model import BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY
from .run import ROOT, json_write


CONTROLLED = {
    "15-noise0": (15, 0), "15-low": (15, .01), "15-mid": (15, .03), "15-high": (15, .05),
    "20-noise0": (20, 0), "20-low": (20, .01), "20-mid": (20, .03), "20-high": (20, .05),
    "25-noise0": (25, 0), "25-low": (25, .01), "25-mid": (25, .03), "25-high": (25, .05),
}
VALIDATION = ("15-low", "20-mid", "25-high")
METHODS = {
    "direct": 0., "joint_1": 1., "joint_01": .1, "restore": 1.,
    "restored": 0., "fusion_random": 0., "fusion_ae": 0.,
}
NOISE_SEED = 482017
TEST_DRAWS = 3


def controlled_images(dataset, train):
    """Blur clean images and estimate a single absolute noise reference from training IDs."""
    blurred = {width: np.stack([apply_psf(image, width, pixel) for image, pixel in
                                zip(dataset.images["clean"], dataset.psize_uas)]) for width in (15, 20, 25)}
    peak = float(np.median(blurred[20][train].max(axis=(1, 2))))
    return blurred, peak


def observation(dataset, blurred, peak, case, draw, rows):
    if case not in CONTROLLED:
        return dataset.images[case][rows]
    width, fraction = CONTROLLED[case]
    pixels = blurred[width][rows]
    if fraction == 0:
        return pixels
    # Share standardized draws across conditions to pair comparisons, and distinguish ID and draw.
    noise = np.stack([np.random.default_rng([NOISE_SEED, draw, int(dataset.ids[row])]).standard_normal(
        (64, 64), dtype=np.float32) for row in rows])
    return pixels + np.float32(peak * fraction) * noise


def wiener(images, specs, pixel_sizes, strength):
    """Wiener deconvolution with the known PSF, unit DC gain, then clipping at zero."""
    freq_y = np.fft.fftfreq(64)[:, None]
    freq_x = np.fft.rfftfreq(64)[None, :]
    power = freq_x ** 2 + freq_y ** 2
    result = []
    for pixels, (case, _) in zip(images, specs):
        sigma = fwhm_to_sigma_px(CONTROLLED[case][0], pixel_sizes)
        transfer = np.exp(-2 * np.pi ** 2 * sigma[:, None, None] ** 2 * power)
        inverse = transfer / (transfer ** 2 + strength)
        inverse[:, 0, 0] = 1
        sharp = np.fft.irfft2(np.fft.rfft2(pixels, axes=(-2, -1)) * inverse, s=(64, 64), axes=(-2, -1))
        result.append(np.maximum(sharp, 0))
    return np.asarray(result, dtype=np.float32)


def run_split(dataset, split_name, out, args):
    split = make_split(dataset, split_name)
    train, validation, test = (split[key] for key in ("train", "validation", "test"))
    out.mkdir(parents=True, exist_ok=False)
    write_split(out / "split.csv", dataset, split)
    device = torch.device(args.device)
    clean_images = dataset.images["clean"]
    scale = float(np.median(clean_images[train].max(axis=(1, 2))))
    blurred, peak = controlled_images(dataset, train)
    clean = torch.as_tensor(clean_images[:, None] / scale, device=device)
    train_specs = [(case, draw) for draw in range(2) for case in CONTROLLED]
    # Use independent draw indices for validation and test. Blur-only and archive cases require one draw.
    val_specs = [(case, 2) for case in VALIDATION]
    test_specs = [(case, draw) for case, (_, fraction) in CONTROLLED.items()
                  for draw in (range(3, 3 + TEST_DRAWS) if fraction else (3,))]
    test_specs.extend((case, -1) for case in ("gaussian", "eht"))
    keys = alignment(dataset.ids[test], dataset.ids[validation], test_specs, val_specs)

    def scaled(specs, indices):
        return np.stack([observation(dataset, blurred, peak, case, draw, indices) for case, draw in specs]) / scale

    def as_input(pixels):
        return torch.as_tensor(pixels[:, :, None], device=device)

    train_x = as_input(scaled(train_specs, train))
    val_np, test_np = scaled(val_specs, validation), scaled(test_specs, test)
    val_x, test_x = as_input(val_np), as_input(test_np)
    controlled_count = len(test_specs) - 2
    strengths = (.0003, .001, .003, .01, .03, .1)
    wiener_validation_mse = {
        str(s): float(np.square(wiener(val_np, val_specs, dataset.psize_uas[validation], s)
                                - clean_images[validation] / scale).mean()) for s in strengths
    }
    strength = float(min(wiener_validation_mse, key=wiener_validation_mse.get))
    save_arrays(out / "observations.npz", keys, inputs=test_np, clean=clean_images[test] / scale,
                        wiener=wiener(test_np[:controlled_count], test_specs[:controlled_count],
                                      dataset.psize_uas[test], strength), ids=dataset.ids[test],
                        targets=dataset.targets[test], validation_targets=dataset.targets[validation])
    source = Path(__file__).resolve().parent
    config = dict(split=split_name, epochs=args.epochs, patience=args.patience, seeds=args.seeds,
                  dataset_sha256=dataset.dataset_sha256, archive_sha256=dataset.archive_sha256,
                  input_archive=str(args.data.resolve()), device=str(device), python=platform.python_version(),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  torch=str(torch.__version__), numpy=np.__version__, scipy=scipy.__version__,
                  scale=scale, train_blurred_median_peak=peak, noise_seed=NOISE_SEED,
                  controlled=CONTROLLED, train_specs=train_specs, validation_specs=val_specs, test_specs=test_specs,
                  reconstruction_weights=METHODS, encoder_channels=WIDTHS, batch_size=BATCH_SIZE,
                  learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, wiener_strength=strength,
                  wiener_validation_mse=wiener_validation_mse,
                  source_sha256={name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                                 for name in ("alignment.py", "autoencoder.py", "autoencoder_run.py", "data.py", "model.py")})
    json_write(out / "config.json", config)
    train_ids, val_ids = (torch.as_tensor(rows, device=device) for rows in (train, validation))

    def train_method(method, seed, inputs, latents=(None, None, None)):
        started = monotonic()
        print(f"{split_name} seed {seed}: {method}", flush=True)
        model = make_model(method, seed, device)
        fitted = fit(model, (inputs[0], train_ids, latents[0]), (inputs[1], val_ids, latents[1]),
                     dataset.targets, clean, seed=seed, epochs=args.epochs, patience=args.patience,
                     reconstruction_weight=METHODS[method])
        preds, restored = evaluate(model, inputs[2], latents=latents[2])
        val_preds, _ = evaluate(model, inputs[1], latents=latents[1])
        metadata = dict(method=method, seed=seed, best_epoch=fitted.best_epoch, history=fitted.history,
                        parameter_count=sum(p.numel() for p in model.parameters()),
                        target_mean=fitted.mean.tolist(), target_std=fitted.std.tolist(), image_power=fitted.image_power)
        stem = out / f"{method}_{seed}"
        torch.save({"model_state": {k: v.cpu() for k, v in model.state_dict().items()}, **metadata},
                   stem.with_suffix(".pt"))
        json_write(stem.with_suffix(".json"), metadata)
        arrays = {}
        if preds is not None:
            arrays["predictions"] = preds.cpu().numpy() * fitted.std + fitted.mean
            arrays["validation_predictions"] = val_preds.cpu().numpy() * fitted.std + fitted.mean
        if restored is not None:
            arrays["restoration"] = restored[:, :, 0].cpu().numpy()
        save_arrays(stem.with_suffix(".npz"), keys, **arrays)
        print(f"{split_name} seed {seed}: {method} finished in {monotonic() - started:.1f}s"
              f" (best epoch {fitted.best_epoch}/{len(fitted.history)})", flush=True)
        return model, restored

    raw = (train_x, val_x, test_x)
    for seed in args.seeds:
        for method in ("direct", "joint_1", "joint_01"):
            train_method(method, seed, raw)
        model, restored_test = train_method("restore", seed, raw)
        restored_train, restored_val = (evaluate(model, x)[1] for x in raw[:2])
        train_method("restored", seed, (restored_train, restored_val, restored_test))
        # Identical fusion initialization and input branch. Only the frozen source weights differ.
        random_encoder = make_model("restore", seed, device)
        for method, encoder in (("fusion_random", random_encoder), ("fusion_ae", model)):
            latents = tuple(evaluate(encoder, x, encode_only=True)[0] for x in raw)
            train_method(method, seed, raw, latents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "dataset.zip")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", choices=SPLIT_NAMES, nargs="+", default=SPLIT_NAMES)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("Use positive epochs and patience and seeds in [0, 2**32).")
    if len(set(args.splits)) != len(args.splits) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Split names and seeds must be distinct.")
    for name in args.splits:
        if (args.out / name).exists():
            parser.error(f"Output already exists for {name}. Choose a new output directory.")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    dataset = load_dataset(args.data)
    for name in args.splits:
        run_split(dataset, name, args.out / name, args)


if __name__ == "__main__":
    main()
