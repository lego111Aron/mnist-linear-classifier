import csv
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from logistic_regression import GradientDescent, MiniBatchSGD, NewtonMethod, hessian
from run_experiments import load_mnist_01

#------------------------------------------------------------------<params>------------------------------------------------------------------

LAMBDAS = (1e-6, 1e-4, 1e-2, 1.0, 100.0)
SCALINGS = ("raw", "unit", "standardized")
METHODS = ("GD", "SGD", "Newton")
MAX_ITER = 500
OUT = Path("results")

#------------------------------------------------------------------<functions>------------------------------------------------------------------

def make_model(method, reg):
    if method == "GD":
        return GradientDescent(regularization=reg, max_iter=MAX_ITER)
    if method == "SGD":
        return MiniBatchSGD(batch_size=64, learning_rate=0.1, decay=1e-3,
                            regularization=reg, max_iter=MAX_ITER, random_state=0)
    return NewtonMethod(regularization=reg, max_iter=MAX_ITER)


def scale(train, test, kind):
    a, b = train[:, :-1], test[:, :-1]
    if kind == "raw":
        a, b = a * 255.0, b * 255.0
    elif kind == "standardized":
        mean, std = a.mean(axis=0), a.std(axis=0)
        std[std == 0] = 1.0
        a, b = (a - mean) / std, (b - mean) / std
    return (np.column_stack((a, np.ones(len(a)))),
            np.column_stack((b, np.ones(len(b)))))


def evaluate(method, reg, X_tr, y_tr, X_te, y_te):
    model = make_model(method, reg)
    model.fit(X_tr, y_tr)
    w = model.coef_
    last = model.history_[-1]
    eig = np.linalg.eigvalsh(hessian(X_tr, y_tr, w, reg))
    return {
        "iterations": model.n_iter_,
        "seconds": last.elapsed_seconds,
        "objective": last.objective,
        "gradient_norm": last.gradient_norm,
        "train_accuracy": np.mean(np.where(X_tr @ w >= 0, 1, -1) == y_tr),
        "test_accuracy": np.mean(np.where(X_te @ w >= 0, 1, -1) == y_te),
        "weight_norm": np.linalg.norm(w),
        "condition_number": eig[-1] / eig[0] if eig[0] > 0 else np.inf,
    }


def plot(rows):
    metrics = ("test_accuracy", "iterations", "condition_number")
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), sharex=True)
    for axis_row, metric in zip(axes, metrics):
        for ax, method in zip(axis_row, METHODS):
            for kind in SCALINGS:
                sel = [r for r in rows if r["method"] == method and r["scaling"] == kind]
                ax.plot([r["lambda"] for r in sel],
                        [r.get(metric, np.nan) for r in sel], "o-", label=kind)
            ax.set(title=method, xlabel="lambda", ylabel=metric, xscale="log")
            if metric != "test_accuracy":
                ax.set_yscale("log")
            ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "regularization_scaling.png", dpi=150)


def main():
    logging.basicConfig(level=logging.WARNING)
    X, y = load_mnist_01()
    order = np.random.default_rng(1).permutation(y.size)
    cut = int(0.8 * y.size)
    train, test = order[:cut], order[cut:]

    rows = []
    for kind in SCALINGS:
        X_tr, X_te = scale(X[train], X[test], kind)
        for reg in LAMBDAS:
            for method in METHODS:
                row = {"scaling": kind, "lambda": reg, "method": method, "error": ""}
                try:
                    row.update(evaluate(method, reg, X_tr, y[train], X_te, y[test]))
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                    row["error"] = str(exc)
                rows.append(row)
                print(row)

    OUT.mkdir(exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUT / "regularization_scaling.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    plot(rows)


if __name__ == "__main__":
    main()