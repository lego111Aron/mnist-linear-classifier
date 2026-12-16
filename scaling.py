import csv
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from run_experiments import _optimizers, load_mnist_01

#------------------------------------------------------------------<params>------------------------------------------------------------------

MAX_ITER = 1000
REPEATS = 3
SAMPLE_SIZES = (500, 1000, 2000, 4000, 8000, 14780)
FEATURE_SIZES = (50, 100, 200, 400, 785)
OUT = Path("results")

#------------------------------------------------------------------<functions>------------------------------------------------------------------

def measure(X, y):
    times = {}
    models = {}
    for _ in range(REPEATS):
        for name, model in _optimizers(MAX_ITER):
            model.fit(X, y)
            times.setdefault(name, []).append(model.history_[-1].elapsed_seconds)
            models[name] = model

    rows = []
    for name, model in models.items():
        total = float(np.median(times[name]))
        rows.append({
            "method": name,
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "iterations": model.n_iter_,
            "hit_max_iter": model.n_iter_ >= MAX_ITER,
            "seconds_total": total,
            "seconds_per_iter": total / max(model.n_iter_, 1),
            "final_objective": model.history_[-1].objective,
            "final_gradient_norm": model.history_[-1].gradient_norm,
        })
        print(f"{name:6s} N={X.shape[0]:5d} d={X.shape[1]:3d} "
              f"iter={model.n_iter_:4d} time={total:.3f}s")
    return rows


def plot(rows_n, rows_d):
    metrics = ("iterations", "seconds_per_iter", "seconds_total")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axis_row, rows, key in zip(axes, (rows_n, rows_d), ("n_samples", "n_features")):
        for ax, metric in zip(axis_row, metrics):
            for method in ("GD", "SGD", "Newton"):
                sel = [r for r in rows if r["method"] == method]
                ax.plot([r[key] for r in sel], [r[metric] for r in sel], "o-", label=method)
            ax.set(xlabel=key, ylabel=metric, xscale="log", yscale="log")
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "scaling.png", dpi=150)


def main():
    logging.basicConfig(level=logging.WARNING)
    X, y = load_mnist_01()

    # for the sake of consistency we use the same subsample of the og dataset for checking diff sample sizes
    order = np.random.default_rng(1).permutation(y.size)
    X, y = X[order], y[order]

    pixels = np.argsort(X[:, :-1].var(axis=0))[::-1]
    bias = X.shape[1] - 1

    rows_n = [row for n in SAMPLE_SIZES for row in measure(X[:n], y[:n])]
    rows_d = [row for d in FEATURE_SIZES
              for row in measure(X[:, np.r_[pixels[:d - 1], bias]], y)]

    OUT.mkdir(exist_ok=True)
    with (OUT / "scaling.csv").open("w", newline="", encoding="utf-8") as file:
        rows = [{"varied": "N", **r} for r in rows_n] + [{"varied": "d", **r} for r in rows_d]
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows_n, rows_d)


if __name__ == "__main__":
    main()
