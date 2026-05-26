# Statistical Analysis in Python: MLE, Least Squares, and Bayesian Updating

MSc Data Analysis Techniques assignment (890F3) — University of Sussex, 2026.

## What this project covers

A Marimo notebook working through three core statistical inference methods, implemented in Python from mathematical first principles.

---

## Questions

### Question 1 — Maximum Likelihood Estimation

Models taxi waiting times using an exponential distribution. Derives the MLE analytically (showing it equals the sample mean), then implements it numerically and compares.

**Key concepts:** likelihood function, log-likelihood, MLE derivation, CDF, conditional expectation.

### Question 2 — Least Squares Fit and Parameter Estimation

Fits multiple curve models to experimental data using `scipy.optimize.curve_fit`. Compares models using chi-squared goodness of fit, reduced chi-squared (χ²/ν), p-values, and AIC with AIC weights.

**Key concepts:** least squares fitting, chi-squared statistic, degrees of freedom, AIC, model comparison.

### Question 3 — Bayesian Updating

Implements a Metropolis-Hastings MCMC sampler from scratch. Starts from a prior, updates it with observed data, and produces a posterior distribution. Includes trace plots, burn-in, and acceptance rate tuning.

**Key concepts:** Bayes' theorem, prior/likelihood/posterior, Markov Chain Monte Carlo, Metropolis-Hastings, acceptance rate, convergence diagnostics.

---

## A note on Marimo

This project uses [Marimo](https://marimo.io/) rather than Jupyter. Marimo is a reactive notebook format where cells automatically re-run when their dependencies change — similar to a spreadsheet. It runs as a `.py` file, which means it is version-control friendly and can be diffed properly.

To run it:

```bash
pip install marimo numpy scipy matplotlib
marimo run statistical_analysis.py
```

Or to edit it interactively:

```bash
marimo edit statistical_analysis.py
```

Before running, update the `path` variable in the first cell to point to the folder containing your data files.

## Tech stack

- Python 3.x
- Marimo
- NumPy
- SciPy (stats, optimize)
- Matplotlib

---

*Part of my MSc Data Science portfolio. See more at [github.com/thankiakash7](https://github.com/thankiakash7)*
