"""Aggregate paired held-out predictions in physical target units."""

import csv
from pathlib import Path

import numpy as np


TARGETS = ("spin", "inclination_deg")
CONDITIONS = ("clean", "gaussian", "eht")


def metrics(targets, predictions):
    residual = predictions - targets
    total = np.square(targets - targets.mean(axis=0)).sum(axis=0)
    r2 = np.full(targets.shape[1], np.nan)
    np.divide(np.square(residual).sum(axis=0), total, out=r2, where=np.ptp(targets, axis=0) > 0)
    return np.abs(residual).mean(axis=0), 1 - r2


def csv_write(path, rows):
    path = Path(path)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def score_predictions(out, dataset, test, runs, architecture):
    targets = dataset.targets[test]
    predictions, scores, levels, contrasts = [], [], [], []
    bootstrap_ids = np.random.default_rng(2026).integers(len(test), size=(2000, len(test)))

    for (method, train_on, test_on, seed), values in runs.items():
        key = dict(method=method, train_on=train_on, test_on=test_on, model_seed=seed)
        mae, r2 = metrics(targets, values)
        for target, error, score in zip(TARGETS, mae, r2):
            scores.append(dict(**key, target=target, mae=error, r2=score if np.isfinite(score) else ""))
        for axis, axis_name in enumerate(TARGETS):
            for level in np.unique(dataset.grid[test, axis]):
                mask = dataset.grid[test, axis] == level
                error = np.abs(values[mask] - targets[mask]).mean(axis=0)
                levels.append(dict(**key, axis=axis_name, level=level, value=targets[mask][0, axis],
                                   n=int(mask.sum()), spin_mae=error[0], inclination_mae_deg=error[1]))
        for pos, row in enumerate(test):
            predictions.append(dict(**key, simulation_id=dataset.ids[row], j_a=dataset.grid[row, 0],
                                    j_inc=dataset.grid[row, 1], spin=targets[pos, 0],
                                    inclination_deg=targets[pos, 1], spin_pred=values[pos, 0],
                                    inclination_pred_deg=values[pos, 1]))

    def add_contrast(name, condition, reference, errors):
        # Resample IDs with all paired predictions and seeds intact.
        mean_by_id = errors.mean(axis=0)
        interval = np.percentile(mean_by_id[bootstrap_ids].mean(axis=1), [2.5, 97.5], axis=0)
        seed_means = errors.mean(axis=1)
        for idx, target in enumerate(TARGETS):
            contrasts.append(dict(comparison=name, condition=condition, reference=reference, target=target,
                                  mean_delta=mean_by_id[:, idx].mean(), lo95=interval[0, idx],
                                  hi95=interval[1, idx], seed_min=seed_means[:, idx].min(),
                                  seed_max=seed_means[:, idx].max(), n_ids=len(test)))

    seeds = sorted({seed for method, _, _, seed in runs if method == architecture})
    if seeds:
        def errors(train_on, test_on):
            return np.stack([np.abs(runs[architecture, train_on, test_on, seed] - targets) for seed in seeds])

        for condition in CONDITIONS:
            matched = errors(condition, condition)
            for (method, train_on, test_on, seed), values in runs.items():
                if train_on == test_on == condition and seed is None:
                    add_contrast("gain_over_baseline", condition, method, np.abs(values - targets) - matched)
            if condition != "clean":
                transferred = errors("clean", condition)
                add_contrast("degradation_penalty", condition, "clean", transferred - errors("clean", "clean"))
                add_contrast("adaptation_gain", condition, "clean-trained", transferred - matched)

    csv_write(out / "predictions.csv", predictions)
    csv_write(out / "scores.csv", scores)
    csv_write(out / "per_level.csv", levels)
    csv_write(out / "paired_differences.csv", contrasts)

    if seeds:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
        absolute = {condition: errors(condition, condition).mean(axis=0) for condition in CONDITIONS}
        for target_idx, target in enumerate(TARGETS):
            vmax = max(values[:, target_idx].max() for values in absolute.values())
            for col, condition in enumerate(CONDITIONS):
                grid = np.full((25, 25), np.nan)
                grid[tuple(dataset.grid[test].T)] = absolute[condition][:, target_idx]
                ax = axes[target_idx, col]
                heatmap = ax.imshow(grid.T, origin="lower", vmin=0, vmax=vmax)
                ax.set(title=f"{condition} · {target}", xlabel="Spin index", ylabel="Inclination index")
            fig.colorbar(heatmap, ax=axes[target_idx], label="Mean absolute error")
        fig.savefig(out / "error_grid.png", dpi=140)
        plt.close(fig)
