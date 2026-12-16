# Regularized Logistic Regression on MNIST (0 vs. 1)

This project implements regularized logistic regression for distinguishing
MNIST digits 0 and 1. It compares full-batch gradient descent (GD), mini-batch
stochastic gradient descent (SGD), and Newton's method.

The objective, gradient, and Hessian are implemented with NumPy. Each optimizer
records the objective value, full-data gradient norm, and elapsed time per
iteration (or epoch for SGD). The L2 penalty applies to every weight,
including the bias coefficient.

## Setup

Activate the project's virtual environment, then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

MNIST is fetched from OpenML by scikit-learn the first time a script runs. The
dataset cache is stored in `.data/` relative to the working directory. The
scripts should be run from the project root for the cache and output paths to
stay inside this project.

The data loader keeps digits 0 and 1, maps labels to -1 and +1 respectively,
scales pixel values to `[0, 1]`, and appends a bias column. The full binary
dataset contains 14,780 samples and 785 columns (784 pixels plus bias).

## Run

Run each experiment from the project root:

```bash
python run_experiments.py
python scaling.py
python regularization.py
```

### Main training run

`run_experiments.py` first checks the analytic gradient and Hessian against
centered finite differences, then trains all three optimizers on the full
0/1 dataset. It logs progress and writes per-iteration metrics to
`results/experiment_results.csv`.

### Scaling experiment

`scaling.py` measures how runtime and iteration counts vary with sample count
and feature count. It repeats each measurement three times, uses the median
runtime, and saves the results and plots to `results/scaling.csv` and
`results/scaling.png`.

### Regularization and feature-scaling experiment

`regularization.py` evaluates five regularization strengths
(`1e-6` through `100`) and three feature treatments: raw pixel values,
unit-scaled pixels, and standardized pixels. It uses a reproducible 80/20
train/test split and records accuracy, objective, iterations, runtime, weight
norm, and Hessian condition number. Results and plots are saved to
`results/regularization_scaling.csv` and
`results/regularization_scaling.png`.

## Tests

Run the unit tests with:

```bash
python -m unittest
```

The optimizer classes (`GradientDescent`, `MiniBatchSGD`, and `NewtonMethod`)
and the objective, gradient, and Hessian functions are available in
`logistic_regression.py`.
