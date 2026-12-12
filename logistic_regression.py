"""Regularized logistic regression and first-/second-order optimizers."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
LOGGER = logging.getLogger(__name__)


def _sigmoid(values: FloatArray) -> FloatArray:
    """Evaluate the sigmoid without overflowing for large-magnitude inputs."""
    result = np.empty_like(values, dtype=np.float64)
    nonnegative = values >= 0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-values[nonnegative]))
    exp_values = np.exp(values[~nonnegative])
    result[~nonnegative] = exp_values / (1.0 + exp_values)
    return result


def _validate_data(
    X: NDArray[np.floating], y: NDArray[np.floating]
) -> tuple[FloatArray, FloatArray]:
    X_array = np.asarray(X, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.float64).reshape(-1)
    if X_array.ndim != 2 or X_array.shape[0] == 0 or X_array.shape[1] == 0:
        raise ValueError("X must be a non-empty two-dimensional array.")
    if y_array.shape[0] != X_array.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")
    if not np.all(np.isfinite(X_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("X and y must contain only finite values.")
    if not np.all(np.isin(y_array, (-1.0, 1.0))):
        raise ValueError("Labels must be encoded as -1 and +1.")
    return X_array, y_array


def objective(
    X: NDArray[np.floating],
    y: NDArray[np.floating],
    w: NDArray[np.floating],
    regularization: float = 1e-4,
) -> float:
    """Return mean logistic loss plus L2 regularization."""
    X_array, y_array = _validate_data(X, y)
    weights = np.asarray(w, dtype=np.float64).reshape(-1)
    if weights.shape != (X_array.shape[1],):
        raise ValueError("w must have one value per column of X.")
    if regularization < 0:
        raise ValueError("regularization must be non-negative.")
    margins = y_array * (X_array @ weights)
    return float(np.mean(np.logaddexp(0.0, -margins)) + regularization / 2 * (weights @ weights))


def gradient(
    X: NDArray[np.floating],
    y: NDArray[np.floating],
    w: NDArray[np.floating],
    regularization: float = 1e-4,
) -> FloatArray:
    """Return the gradient of :func:`objective`."""
    X_array, y_array = _validate_data(X, y)
    weights = np.asarray(w, dtype=np.float64).reshape(-1)
    if weights.shape != (X_array.shape[1],):
        raise ValueError("w must have one value per column of X.")
    if regularization < 0:
        raise ValueError("regularization must be non-negative.")
    signed_weights = y_array * (X_array @ weights)
    probabilities = _sigmoid(-signed_weights)
    return -(X_array.T @ (y_array * probabilities)) / y_array.size + regularization * weights


def hessian(
    X: NDArray[np.floating],
    y: NDArray[np.floating],
    w: NDArray[np.floating],
    regularization: float = 1e-4,
) -> FloatArray:
    """Return the Hessian of :func:`objective`."""
    X_array, y_array = _validate_data(X, y)
    weights = np.asarray(w, dtype=np.float64).reshape(-1)
    if weights.shape != (X_array.shape[1],):
        raise ValueError("w must have one value per column of X.")
    if regularization < 0:
        raise ValueError("regularization must be non-negative.")
    signed_weights = y_array * (X_array @ weights)
    probabilities = _sigmoid(signed_weights)
    curvature = probabilities * (1.0 - probabilities)
    weighted_X = X_array * curvature[:, np.newaxis]
    return (X_array.T @ weighted_X) / y_array.size + regularization * np.eye(weights.size)


@dataclass(frozen=True)
class IterationRecord:
    """Metrics measured at an optimizer iterate."""

    iteration: int
    objective: float
    gradient_norm: float
    elapsed_seconds: float


class _Optimizer:
    def __init__(
        self,
        regularization: float = 1e-4,
        max_iter: int = 1000,
        tol: float = 1e-5,
    ) -> None:
        if regularization < 0:
            raise ValueError("regularization must be non-negative.")
        if max_iter < 1:
            raise ValueError("max_iter must be at least 1.")
        if tol <= 0:
            raise ValueError("tol must be positive.")
        self.regularization = regularization
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: FloatArray | None = None
        self.history_: list[IterationRecord] = []
        self.n_iter_: int = 0

    def _record(
        self, iteration: int, X: FloatArray, y: FloatArray, w: FloatArray, started: float
    ) -> FloatArray:
        grad = gradient(X, y, w, self.regularization)
        record = IterationRecord(
            iteration=iteration,
            objective=objective(X, y, w, self.regularization),
            gradient_norm=float(np.linalg.norm(grad)),
            elapsed_seconds=time.perf_counter() - started,
        )
        self.history_.append(record)
        LOGGER.info(
            "%s iteration=%d objective=%.10g gradient_norm=%.6g elapsed=%.3fs",
            type(self).__name__,
            iteration,
            record.objective,
            record.gradient_norm,
            record.elapsed_seconds,
        )
        return grad

    def _line_search(
        self,
        X: FloatArray,
        y: FloatArray,
        w: FloatArray,
        direction: FloatArray,
        grad: FloatArray,
        initial_step: float,
    ) -> float:
        step = initial_step
        current = objective(X, y, w, self.regularization)
        directional_derivative = float(grad @ direction)
        while step > 1e-12:
            candidate = w + step * direction
            if objective(X, y, candidate, self.regularization) <= (
                current + 1e-4 * step * directional_derivative
            ):
                return step
            step *= 0.5
        raise RuntimeError("Backtracking line search failed to find a valid step.")

    def _finish(self, w: FloatArray, n_iter: int) -> Self:
        self.coef_ = w.copy()
        self.n_iter_ = n_iter
        return self

class GradientDescent(_Optimizer):
    """Full-batch gradient descent with optional Armijo backtracking."""

    def __init__(
        self,
        learning_rate: float = 1.0,
        regularization: float = 1e-4,
        max_iter: int = 1000,
        tol: float = 1e-5,
        line_search: bool = True,
    ) -> None:
        super().__init__(regularization, max_iter, tol)
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        self.learning_rate = learning_rate
        self.line_search = line_search

    def fit(
        self, X: NDArray[np.floating], y: NDArray[np.floating]
    ) -> GradientDescent:
        X_array, y_array = _validate_data(X, y)
        w = np.zeros(X_array.shape[1], dtype=np.float64)
        self.history_ = []
        started = time.perf_counter()
        grad = self._record(0, X_array, y_array, w, started)
        for iteration in range(1, self.max_iter + 1):
            if np.linalg.norm(grad) < self.tol:
                return self._finish(w, iteration - 1)
            direction = -grad
            step = (
                self._line_search(X_array, y_array, w, direction, grad, self.learning_rate)
                if self.line_search
                else self.learning_rate
            )
            w = w + step * direction
            grad = self._record(iteration, X_array, y_array, w, started)
        return self._finish(w, self.max_iter)


class MiniBatchSGD(_Optimizer):
    """Mini-batch stochastic gradient descent with an optional decay schedule."""

    def __init__(
        self,
        batch_size: int = 64,
        learning_rate: float = 0.1,
        decay: float = 1e-3,
        regularization: float = 1e-4,
        max_iter: int = 100,
        tol: float = 1e-5,
        random_state: int = 0,
    ) -> None:
        super().__init__(regularization, max_iter, tol)
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")
        if learning_rate <= 0 or decay < 0:
            raise ValueError("learning_rate must be positive and decay non-negative.")
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.decay = decay
        self.random_state = random_state

    def fit(self, X: NDArray[np.floating], y: NDArray[np.floating]) -> MiniBatchSGD:
        X_array, y_array = _validate_data(X, y)
        n_samples = y_array.size
        w = np.zeros(X_array.shape[1], dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.history_ = []
        started = time.perf_counter()
        grad = self._record(0, X_array, y_array, w, started)
        update = 0

        for epoch in range(1, self.max_iter + 1):
            for start in range(0, n_samples, self.batch_size):
                if start == 0:
                    permutation = rng.permutation(n_samples)
                indices = permutation[start : start + self.batch_size]
                X_batch = X_array[indices]
                y_batch = y_array[indices]
                margins = y_batch * (X_batch @ w)
                probabilities = _sigmoid(-margins)
                batch_grad = (
                    -(X_batch.T @ (y_batch * probabilities)) / indices.size
                    + self.regularization * w
                )
                step = self.learning_rate / (1.0 + self.decay * update)
                w -= step * batch_grad
                update += 1
            grad = self._record(epoch, X_array, y_array, w, started)
            if np.linalg.norm(grad) < self.tol:
                return self._finish(w, epoch)
        return self._finish(w, self.max_iter)


class NewtonMethod(_Optimizer):
    """Newton's method with a linear solve and optional backtracking."""

    def __init__(
        self,
        regularization: float = 1e-4,
        max_iter: int = 100,
        tol: float = 1e-5,
        line_search: bool = True,
    ) -> None:
        super().__init__(regularization, max_iter, tol)
        self.line_search = line_search

    def fit(self, X: NDArray[np.floating], y: NDArray[np.floating]) -> NewtonMethod:
        X_array, y_array = _validate_data(X, y)
        w = np.zeros(X_array.shape[1], dtype=np.float64)
        self.history_ = []
        started = time.perf_counter()
        grad = self._record(0, X_array, y_array, w, started)

        for iteration in range(1, self.max_iter + 1):
            if np.linalg.norm(grad) < self.tol:
                return self._finish(w, iteration - 1)
            hess = hessian(X_array, y_array, w, self.regularization)
            direction = np.linalg.solve(hess, -grad)
            decrement = float(-grad @ direction) / 2.0
            if decrement < self.tol:
                return self._finish(w, iteration - 1)
            step = (
                self._line_search(X_array, y_array, w, direction, grad, 1.0)
                if self.line_search
                else 1.0
            )
            w = w + step * direction
            grad = self._record(iteration, X_array, y_array, w, started)
        return self._finish(w, self.max_iter)
