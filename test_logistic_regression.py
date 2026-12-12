import unittest

import numpy as np

from logistic_regression import (
    GradientDescent,
    MiniBatchSGD,
    NewtonMethod,
    gradient,
    hessian,
    objective,
)


class LogisticRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(42)
        self.X = rng.normal(size=(120, 8))
        true_w = rng.normal(size=8)
        self.y = np.where(self.X @ true_w >= 0, 1.0, -1.0)
        self.w = rng.normal(size=8) * 0.2
        self.regularization = 0.05

    def test_gradient_and_hessian_match_finite_differences(self) -> None:
        epsilon = 1e-5
        numeric_gradient = np.empty_like(self.w)
        numeric_hessian = np.empty((self.w.size, self.w.size))
        for column in range(self.w.size):
            offset = np.zeros_like(self.w)
            offset[column] = epsilon
            numeric_gradient[column] = (
                objective(self.X, self.y, self.w + offset, self.regularization)
                - objective(self.X, self.y, self.w - offset, self.regularization)
            ) / (2 * epsilon)
            numeric_hessian[:, column] = (
                gradient(self.X, self.y, self.w + offset, self.regularization)
                - gradient(self.X, self.y, self.w - offset, self.regularization)
            ) / (2 * epsilon)

        np.testing.assert_allclose(
            gradient(self.X, self.y, self.w, self.regularization),
            numeric_gradient,
            rtol=1e-6,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            hessian(self.X, self.y, self.w, self.regularization),
            numeric_hessian,
            rtol=1e-6,
            atol=1e-8,
        )

    def test_all_optimizers_reduce_objective_and_record_metrics(self) -> None:
        optimizers = (
            GradientDescent(regularization=self.regularization, max_iter=100),
            MiniBatchSGD(
                batch_size=32,
                learning_rate=0.1,
                regularization=self.regularization,
                max_iter=20,
            ),
            NewtonMethod(regularization=self.regularization, max_iter=30),
        )
        for optimizer in optimizers:
            with self.subTest(optimizer=type(optimizer).__name__):
                optimizer.fit(self.X, self.y)
                self.assertIsNotNone(optimizer.coef_)
                self.assertLess(optimizer.history_[-1].objective, optimizer.history_[0].objective)
                self.assertEqual(len(optimizer.history_), optimizer.n_iter_ + 1)
                self.assertGreaterEqual(optimizer.history_[-1].elapsed_seconds, 0)
                self.assertTrue(
                    all(record.gradient_norm >= 0 for record in optimizer.history_)
                )

    def test_extreme_margins_remain_finite(self) -> None:
        X = np.array([[1e3], [-1e3]])
        y = np.array([1.0, -1.0])
        w = np.array([1.0])
        self.assertTrue(np.isfinite(objective(X, y, w)))
        self.assertTrue(np.all(np.isfinite(gradient(X, y, w))))
        self.assertTrue(np.all(np.isfinite(hessian(X, y, w))))

    def test_invalid_labels_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            objective(self.X, np.zeros(self.y.shape), self.w)


if __name__ == "__main__":
    unittest.main()
