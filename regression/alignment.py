"""Verify observation and simulation order and detect changes after an export."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def alignment(test_ids, validation_ids, test_specs, validation_specs):
    def specs(rows):
        return np.asarray([f"{case}:{draw}" for case, draw in rows])

    return dict(test_ids=np.asarray(test_ids), validation_ids=np.asarray(validation_ids),
                test_observations=specs(test_specs), validation_observations=specs(validation_specs))


def expected_alignment(path, config):
    with (path / "split.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    ids = [[int(row["id"]) for row in rows if row["partition"] == partition]
           for partition in ("test", "validation")]
    return alignment(*ids, config["test_specs"], config["validation_specs"])


def save_arrays(path, keys, **arrays):
    np.savez_compressed(path, **keys, **arrays)
    path.with_suffix(".sha256").write_text(sha256(path) + "\n", encoding="ascii")


def load_arrays(path, keys):
    seal = path.with_suffix(".sha256")
    has_seal = seal.is_file()
    if has_seal:
        expected = seal.read_text(encoding="ascii").strip()
    else:
        legacy = Path(__file__).with_name("legacy_autoencoder_hashes.json")
        expected = json.loads(legacy.read_text(encoding="ascii")).get(path.parent.name, {}).get(path.name)
    if expected is None or sha256(path) != expected:
        raise ValueError(f"Missing or invalid array integrity record: {path}")
    with np.load(path, allow_pickle=False) as source:
        if has_seal:
            for key, values in keys.items():
                if key not in source or not np.array_equal(source[key], values):
                    raise ValueError(f"Misaligned {key}: {path}")
        return {name: source[name] for name in source.files if name not in keys}
