"""Load matched intensity images and prepare the direct-regression splits."""

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

from Deniz.simple.Blurring.blurring import pixel_size_uas


CONDITION_FOLDERS = {
    "clean": "clean_imgs",
    "gaussian": "blurredNnoisy_imgs",
    "eht": "EHTblurred_imgs",
}
INDEX = "clean_imgs/index.csv"
IMAGE_SHAPE = (64, 64)
PSF_FWHM_UAS = 20.0
NOISE_FRACTION = 0.03
SPLIT_NAMES = ("random", "spin_gap", "inclination_gap")


@dataclass(frozen=True)
class Dataset:
    ids: np.ndarray
    files: tuple[str, ...]
    targets: np.ndarray
    grid: np.ndarray
    images: dict[str, np.ndarray]
    noise_std: np.ndarray
    psize_uas: np.ndarray
    eht_seed: np.ndarray
    archive_sha256: str | None
    dataset_sha256: str


def load_dataset(root):
    """Read an extracted dataset directory or its ZIP without changing the pixels."""
    root = Path(root)
    if root.is_dir():
        names = [
            path.relative_to(root).as_posix()
            for folder in CONDITION_FOLDERS.values()
            for path in (root / folder).glob("*.npz")
        ]
        return _load(lambda name: (root / name).read_bytes(), names, None)
    if not root.is_file():
        raise FileNotFoundError(f"Dataset path does not exist: {root}")

    with root.open("rb") as source:
        archive_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    with ZipFile(root) as archive:
        names = archive.namelist()
        indexes = [name for name in names if name == INDEX or name.endswith("/" + INDEX)]
        if len(indexes) != 1:
            raise ValueError(f"Expected one {INDEX} in {root}, found {len(indexes)}")
        prefix = indexes[0].removesuffix(INDEX)
        folder_prefixes = tuple(prefix + folder + "/" for folder in CONDITION_FOLDERS.values())
        image_names = [
            name.removeprefix(prefix)
            for name in names
            if name.startswith(folder_prefixes) and name.endswith(".npz")
        ]
        return _load(lambda name: archive.read(prefix + name), image_names, archive_sha256)


def _load(read, names, archive_sha256):
    dataset_hash = hashlib.sha256()

    def read_and_hash(name):
        payload = read(name)
        dataset_hash.update(name.encode("utf-8") + b"\0" + hashlib.sha256(payload).digest())
        return payload

    index_text = read_and_hash(INDEX).decode("utf-8-sig")
    rows = sorted(csv.DictReader(io.StringIO(index_text)), key=lambda row: int(row["id"]))
    ids = np.array([int(row["id"]) for row in rows], dtype=int)
    files = tuple(row["file"] for row in rows)
    filenames = set(files)
    grid = np.array([[int(row["j_a"]), int(row["j_inc"])] for row in rows], dtype=int)
    targets = np.array([[float(row["spin"]), float(row["inc_deg"])] for row in rows])
    if (
        not np.array_equal(ids, np.arange(625))
        or grid.shape != (625, 2)
        or np.any((grid < 0) | (grid > 24))
        or not np.array_equal(ids, 25 * grid[:, 0] + grid[:, 1])
    ):
        raise ValueError("Expected a complete 25-by-25 grid with IDs 25*j_a+j_inc")
    if not np.all(np.isfinite(targets)):
        raise ValueError("Simulation labels must be finite")
    if len(filenames) != len(files) or any(
        name != PurePosixPath(name).name or "\\" in name or not name.endswith(".npz")
        for name in files
    ):
        raise ValueError("Expected one distinct .npz basename per simulation in the index")
    expected = {folder + "/" + name for folder in CONDITION_FOLDERS.values() for name in files}
    actual = set(names)
    if len(names) != len(actual) or expected != actual:
        raise ValueError(
            f"Image files do not match the index (missing={len(expected - actual)}, "
            f"extra={len(actual - expected)}, duplicate={len(names) - len(actual)})"
        )

    images = {
        condition: np.empty((len(ids), *IMAGE_SHAPE), dtype=np.float32)
        for condition in CONDITION_FOLDERS
    }
    noise_std = np.empty(len(ids))
    psize_uas = np.empty(len(ids))
    eht_seed = np.empty(len(ids), dtype=int)
    for condition, folder in CONDITION_FOLDERS.items():
        for index, name in enumerate(files):
            relative = folder + "/" + name
            with np.load(io.BytesIO(read_and_hash(relative)), allow_pickle=False) as record:
                image = record["image"]
                if image.shape != IMAGE_SHAPE or image.dtype != np.float32 or not np.isfinite(image).all():
                    raise ValueError(f"Expected a finite float32 {IMAGE_SHAPE} image in {relative}")
                meta = json.loads(str(record["meta"]))
                if (
                    meta["id"] != ids[index]
                    or not np.array_equal([meta["j_a"], meta["j_inc"]], grid[index])
                    or not np.allclose([meta["spin_case"], meta["i_case"]], targets[index], rtol=0, atol=1e-12)
                ):
                    raise ValueError(f"Simulation metadata does not match the index in {relative}")
                images[condition][index] = image
                if condition == "clean":
                    psize_uas[index] = pixel_size_uas(record)
                elif condition == "gaussian":
                    if (
                        float(record["psf_fwhm_uas"]) != PSF_FWHM_UAS
                        or float(record["noise_fraction"]) != NOISE_FRACTION
                    ):
                        raise ValueError(f"Unexpected Gaussian recipe in {relative}")
                    noise_std[index] = float(record["noise_std"])
                else:
                    eht_seed[index] = int(record["eht_seed"])

    if (
        not np.isfinite(psize_uas).all() or np.any(psize_uas <= 0)
        or not np.isfinite(noise_std).all() or np.any(noise_std <= 0)
        or np.any(eht_seed <= 0) or len(np.unique(eht_seed)) != len(ids)
    ):
        raise ValueError("Expected positive angular pixel sizes and Gaussian noise SDs and unique nonzero EHT seeds")
    return Dataset(
        ids, files, targets, grid, images, noise_std, psize_uas, eht_seed, archive_sha256,
        dataset_hash.hexdigest(),
    )


def make_split(dataset, name):
    """Return row indices for the four disjoint partitions of a frozen split."""
    if name == "random":
        order = np.random.default_rng(2026).permutation(len(dataset.ids))
        return {"train": order[:437], "validation": order[437:531], "test": order[531:], "buffer": order[:0]}
    if name not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {name!r}. Choose from {', '.join(SPLIT_NAMES)}")

    levels = dataset.grid[:, 0 if name == "spin_gap" else 1]
    validation = np.isin(levels, [5, 6, 7])
    test = np.isin(levels, [15, 16, 17])
    buffer = np.isin(levels, [4, 8, 14, 18])
    return {
        "train": np.flatnonzero(~(validation | test | buffer)),
        "validation": np.flatnonzero(validation),
        "test": np.flatnonzero(test),
        "buffer": np.flatnonzero(buffer),
    }


def write_split(path, dataset, split):
    """Write the designated order as well as simulation identities and targets."""
    with Path(path).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["partition", "partition_order", "id", "file", "j_a", "j_inc", "spin", "inc_deg"])
        for partition, indices in split.items():
            for order, index in enumerate(indices):
                writer.writerow([
                    partition, order, dataset.ids[index], dataset.files[index],
                    *dataset.grid[index], *dataset.targets[index],
                ])
