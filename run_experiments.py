"""Run derivative checks and MNIST optimization/scaling experiments."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import fetch_openml

from logistic_regression import (
    GradientDescent,
    MiniBatchSGD,
    NewtonMethod,
    _validate_data,
    gradient,
    hessian,
    objective,
)

FloatArray = NDArray[np.float64]
OptimizerModel = GradientDescent | MiniBatchSGD | NewtonMethod
RESULTS_PATH = Path("results/experiment_results.csv")
LOGGER = logging.getLogger(__name__)


def load_mnist_01() -> tuple[FloatArray, FloatArray]:
    """Download/cache MNIST, keep digits 0/1, scale pixels and add a bias column."""
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff", data_home=".data")
    raw_labels = np.asarray(mnist.target).astype(str)
    keep = np.isin(raw_labels, ("0", "1"))
    X = np.asarray(mnist.data[keep], dtype=np.float64) / 255.0
    y = np.where(raw_labels[keep] == "1", 1.0, -1.0)
    X = np.column_stack((X, np.ones(X.shape[0], dtype=np.float64)))
    return _validate_data(X, y)


def check_derivatives(seed: int = 7, dimensions: int = 50) -> tuple[float, float]:
    """Compare analytic gradient and Hessian with centered finite differences."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(80, dimensions))
    y = rng.choice((-1.0, 1.0), size=X.shape[0])
    w = rng.normal(size=dimensions) * 0.1
    reg = 0.03
    epsilon = 1e-5
    analytic_grad = gradient(X, y, w, reg)
    numeric_grad = np.empty(dimensions)
    numeric_hess = np.empty((dimensions, dimensions))
    for column in range(dimensions):
        offset = np.zeros(dimensions)
        offset[column] = epsilon
        numeric_grad[column] = (
            objective(X, y, w + offset, reg) - objective(X, y, w - offset, reg)
        ) / (2 * epsilon)
        numeric_hess[:, column] = (
            gradient(X, y, w + offset, reg) - gradient(X, y, w - offset, reg)
        ) / (2 * epsilon)
    grad_error = float(np.max(np.abs(analytic_grad - numeric_grad)))
    hess_error = float(np.max(np.abs(hessian(X, y, w, reg) - numeric_hess)))
    LOGGER.info("Gradient check max error: %.3e", grad_error)
    LOGGER.info("Hessian check max error: %.3e", hess_error)
    if grad_error > 1e-7 or hess_error > 1e-7:
        raise AssertionError("Finite-difference derivative check failed.")
    return grad_error, hess_error


def _optimizers(max_iter: int) -> Iterable[tuple[str, OptimizerModel]]:
    return (
        ("GD", GradientDescent(regularization=1e-3, max_iter=max_iter)),
        (
            "SGD",
            MiniBatchSGD(
                batch_size=64,
                learning_rate=0.1,
                decay=1e-3,
                regularization=1e-3,
                max_iter=max_iter,
                random_state=0,
            ),
        ),
        ("Newton", NewtonMethod(regularization=1e-3, max_iter=max_iter)),
    )


def _run_one(
    name: str,
    model: OptimizerModel,
    X: FloatArray,
    y: FloatArray,
    n_samples: int,
    n_features: int,
) -> list[dict[str, float | int | str]]:
    model.fit(X, y)
    records = [
        {
            "method": name,
            "n_samples": n_samples,
            "n_features": n_features,
            "iteration": record.iteration,
            "objective": record.objective,
            "gradient_norm": record.gradient_norm,
            "elapsed_seconds": record.elapsed_seconds,
        }
        for record in model.history_
    ]
    LOGGER.info(
        "%s N=%d d=%d iterations=%d final_objective=%.8g elapsed=%.3fs",
        name,
        n_samples,
        n_features,
        model.n_iter_,
        model.history_[-1].objective,
        model.history_[-1].elapsed_seconds,
    )
    return records


def _save_results(rows: list[dict[str, float | int | str]]) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "method",
        "n_samples",
        "n_features",
        "iteration",
        "objective",
        "gradient_norm",
        "elapsed_seconds",
    )
    with RESULTS_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    LOGGER.info("Saved per-iteration metrics to %s", RESULTS_PATH)


def _smoke_data(X: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    rng = np.random.default_rng(0)
    indices = rng.permutation(y.size)[:500]
    # Keep 49 pixels and the final bias column to obtain d=50.
    return X[indices][:, np.r_[0:49, X.shape[1] - 1]], y[indices]


def run(mode: str) -> None:
    check_derivatives()
    X, y = load_mnist_01()
    LOGGER.info("Loaded 0/1 MNIST: N=%d, d=%d", X.shape[0], X.shape[1])
    rows: list[dict[str, float | int | str]] = []

    if mode in ("smoke", "all"):
        X_smoke, y_smoke = _smoke_data(X, y)
        for name, model in _optimizers(100):
            rows.extend(_run_one(name, model, X_smoke, y_smoke, *X_smoke.shape))

    if mode in ("full", "all"):
        for name, model in _optimizers(100):
            rows.extend(_run_one(name, model, X, y, *X.shape))

    if mode in ("scaling", "all"):
        rng = np.random.default_rng(1)
        sample_sizes = (500, 2000, min(5000, y.size))
        feature_sizes = (50, 100, min(200, X.shape[1]))
        for n_samples, n_features in zip(sample_sizes, feature_sizes, strict=True):
            indices = rng.permutation(y.size)[:n_samples]
            X_case = X[indices][:, np.r_[0 : n_features - 1, X.shape[1] - 1]]
            y_case = y[indices]
            for name, model in _optimizers(50):
                rows.extend(_run_one(name, model, X_case, y_case, *X_case.shape))
    _save_results(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("smoke", "full", "scaling", "all"),
        default="smoke",
        help="MNIST experiment to run; 'all' runs every experiment.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.mode)


if __name__ == "__main__":
    main()
