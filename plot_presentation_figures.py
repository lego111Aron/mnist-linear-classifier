"""Generate convergence and learned-weight figures for the presentation."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from numpy.typing import NDArray

from logistic_regression import NewtonMethod
from run_experiments import _optimizers, load_mnist_01

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CONVERGENCE_CSV = RESULTS / "experiment_results.csv"
METHODS = ("GD", "SGD", "Newton")
METHOD_LABELS = {
    "GD": "Gradient Descent",
    "SGD": "Mini-batch SGD",
    "Newton": "Newton",
}
COLORS = {"GD": "#377eb8", "SGD": "#ff7f00", "Newton": "#4daf4a"}
LOGGER = logging.getLogger(__name__)


class ConvergenceRow(TypedDict):
    method: str
    n_samples: int
    n_features: int
    iteration: int
    objective: float
    gradient_norm: float
    elapsed_seconds: float


def _run_convergence_models(X: NDArray[np.floating], y: NDArray[np.floating]) -> list[ConvergenceRow]:
    rows: list[ConvergenceRow] = []
    for method, model in _optimizers(100):
        model.fit(X, y)
        for record in model.history_:
            rows.append(
                {
                    "method": method,
                    "n_samples": int(X.shape[0]),
                    "n_features": int(X.shape[1]),
                    "iteration": record.iteration,
                    "objective": record.objective,
                    "gradient_norm": record.gradient_norm,
                    "elapsed_seconds": record.elapsed_seconds,
                }
            )
    return rows


def _read_convergence_rows() -> list[ConvergenceRow]:
    if not CONVERGENCE_CSV.is_file():
        LOGGER.info("No convergence CSV found; training models to create plot data.")
        X, y = load_mnist_01()
        return _run_convergence_models(X, y)

    required = {
        "method",
        "n_samples",
        "n_features",
        "iteration",
        "objective",
        "gradient_norm",
        "elapsed_seconds",
    }
    with CONVERGENCE_CSV.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"{CONVERGENCE_CSV} is missing required columns.")
        rows: list[ConvergenceRow] = [
            {
                "method": row["method"],
                "n_samples": int(row["n_samples"]),
                "n_features": int(row["n_features"]),
                "iteration": int(row["iteration"]),
                "objective": float(row["objective"]),
                "gradient_norm": float(row["gradient_norm"]),
                "elapsed_seconds": float(row["elapsed_seconds"]),
            }
            for row in reader
        ]

    if not rows:
        raise ValueError(f"{CONVERGENCE_CSV} contains no convergence records.")

    datasets = {(row["n_samples"], row["n_features"]) for row in rows}
    selected_dataset = max(datasets)
    selected = [
        row
        for row in rows
        if (row["n_samples"], row["n_features"]) == selected_dataset
    ]
    if not set(METHODS).issubset({row["method"] for row in selected}):
        LOGGER.warning(
            "CSV does not contain all three methods for the largest dataset; "
            "training models to create plot data."
        )
        X, y = load_mnist_01()
        return _run_convergence_models(X, y)
    return selected


def plot_convergence(rows: list[ConvergenceRow]) -> None:
    n_samples, n_features = max(
        (row["n_samples"], row["n_features"]) for row in rows
    )
    rows = [
        row
        for row in rows
        if (row["n_samples"], row["n_features"]) == (n_samples, n_features)
    ]
    f_star = min(row["objective"] for row in rows)
    floor = max(np.finfo(float).eps * max(1.0, abs(f_star)), np.finfo(float).tiny)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    panels = (
        (axes[0, 0], "objective", "Iteration / epoch", True),
        (axes[0, 1], "objective", "Elapsed time (seconds)", False),
        (axes[1, 0], "gradient_norm", "Iteration / epoch", True),
        (axes[1, 1], "gradient_norm", "Elapsed time (seconds)", False),
    )

    for axis, metric, x_label, use_iteration in panels:
        for method in METHODS:
            method_rows = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: row["iteration"],
            )
            x_values = [
                row["iteration"] if use_iteration else row["elapsed_seconds"]
                for row in method_rows
            ]
            if metric == "objective":
                y_values = [
                    max(row["objective"] - f_star, floor) for row in method_rows
                ]
                y_label = r"$f(w)-f^*$ (empirical best)"
            else:
                y_values = [
                    max(row["gradient_norm"], floor) for row in method_rows
                ]
                y_label = r"$\|\nabla f(w)\|_2$"
            axis.plot(
                x_values,
                y_values,
                color=COLORS[method],
                label=METHOD_LABELS[method],
                linewidth=2.2,
                marker="o",
                markersize=3.5,
                markevery=max(1, len(method_rows) // 12),
            )
        axis.set_yscale("log")
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(frameon=False)

    fig.suptitle(
        f"Convergence comparison (N={n_samples:,}, d={n_features})",
        fontsize=16,
        fontweight="bold",
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "convergence_comparison.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", output)


def plot_weights() -> None:
    X, y = load_mnist_01()
    regularization_values = (1e-4, 1.0)
    weight_vectors: list[NDArray[np.float64]] = []
    for regularization in regularization_values:
        model = NewtonMethod(regularization=regularization, max_iter=100)
        model.fit(X, y)
        if model.coef_ is None:
            raise RuntimeError("Newton optimizer did not produce fitted weights.")
        if model.coef_.size != 785:
            raise ValueError(
                f"Expected 785 weights (784 pixels and bias), got {model.coef_.size}."
            )
        weight_vectors.append(model.coef_[:-1].reshape(28, 28))
        LOGGER.info(
            "Fitted heatmap model lambda=%g after %d iterations; weight norm=%.6g",
            regularization,
            model.n_iter_,
            np.linalg.norm(model.coef_),
        )

    color_limit = max(float(np.max(np.abs(weights))) for weights in weight_vectors)
    if color_limit == 0:
        color_limit = 1.0
    norm = TwoSlopeNorm(vmin=-color_limit, vcenter=0.0, vmax=color_limit)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
    image = None
    for axis, regularization, weights in zip(
        axes, regularization_values, weight_vectors, strict=True
    ):
        image = axis.imshow(weights, cmap="RdBu_r", norm=norm, interpolation="nearest")
        axis.set_title(
            rf"$\lambda={regularization:g}$" + "\n"
            + rf"$\|w\|_2={np.linalg.norm(weights):.3g}$",
            fontsize=13,
        )
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_xlabel("Positive: digit 1; negative: digit 0")

    if image is not None:
        fig.colorbar(image, ax=axes, shrink=0.85, label="Learned pixel weight")
    fig.suptitle("Learned logistic-regression weights", fontsize=16, fontweight="bold")
    output = RESULTS / "weights_heatmap.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved %s", output)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plot_convergence(_read_convergence_rows())
    plot_weights()


if __name__ == "__main__":
    main()
