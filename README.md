# BayeSpace

Bayesian regression and Gaussian-process inference for spatial environmental models, built on
[NumPyro](https://num.pyro.ai/) and JAX. Write the forward model as an equation, attach priors
parameterised by their modes, sample with NUTS, and get every run saved with its configuration so it
can be reloaded rather than repeated.

It is for researchers who know the physics of their problem, a dispersion formula, a burn-rate law, any
closed-form model, and want posterior distributions for its unknown coefficients from sparse, noisy
spatial measurements, without writing a probabilistic program for every change of prior, likelihood or
data. Problems with no known equation can use the Gaussian process toolbox instead.

BayeSpace was written for the PhD thesis *BayeSpace: applying Bayesian statistics to environmental and
ecological phenomena* ([S. Davis](https://restlessoptimism.com/about), University of Sydney, 2025). Its two case studies are the inference of
Gaussian-plume dispersion coefficients from drone transects of a marine cloud brightening plume, and
Gaussian-process species-distribution models. Release `v0.1.0` is the commit used for the dispersion
paper; `v0.2.0` adds packaging, tests and the fixes listed in the changelog; `v0.3.0`
corrects the simulated noise and the log-normal prior width and adds the checks, partial pooling and
residual Gaussian process described below. The [changelog](CHANGELOG.md) lists every change, and the
API reference is at <https://cradsdavis-cell.github.io/BayeSpace/>.

## Install

```bash
pip install git+https://github.com/cradsdavis-cell/BayeSpace.git
```

Add ArviZ for cross-validation and model comparison with
`pip install "bayespace[arviz] @ git+https://github.com/cradsdavis-cell/BayeSpace.git"`,
or, for development:

```bash
git clone https://github.com/cradsdavis-cell/BayeSpace.git
cd BayeSpace
pip install -e ".[test]"
pytest
```

Python 3.10 or later (tested on 3.10, 3.12 and 3.13). `pip` installs the dependencies listed in
`pyproject.toml`: JAX and NumPyro (sampling), SymPy (model expressions), scikit-learn (Gaussian
processes), NumPy, SciPy and pandas (numerics), joblib (saving fitted Gaussian processes), and
matplotlib, matplotlib-label-lines, imageio, statsmodels and beautifulsoup4 (plots and diagnostics),
with geopy used by the raw-data processor. CPU JAX is installed by default; follow the JAX instructions
for GPU builds. On a CPU, chains run one after another unless you call
`numpyro.set_host_device_count(n)` before importing JAX.
BayeSpace switches JAX to 64-bit floats when it is imported, because 32-bit is too coarse for models whose
terms span many orders of magnitude; set the environment variable `BAYESPACE_X64=0` to keep JAX's 32-bit
default.
Data and results are written under `data/` and `results/` in the current working directory.

## Quickstart

Simulate a noisy line, infer its slope and intercept, and plot the diagnostics.

```python
import pandas as pd
from bayespace import Model, Likelihood, Parameter, Sampler, Domain, RegressionVisualiser, SimDataProcessor

# a forward model is an equation string; 'line' (y = a*x + b) is one of those shipped in models.json
truth = Model('line').add_fixed_model_param('a', 1).add_fixed_model_param('b', 1)
domain = Domain(1, 'linear').add_domain_param('min', 0).add_domain_param('max', 100).add_domain_param('n_points', 50)
domain.build_domain()
data = SimDataProcessor('linear_example', truth, domain, noise_dist='gaussian', noise_level=1, seed=0)

a = Parameter(name='a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 1)
b = Parameter(name='b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 1)
sigma = Parameter(name='sigma', prior_select='uniform').add_prior_param('low', 0.0001).add_prior_param('high', 5)

sampler = Sampler(pd.Series({'a': a, 'b': b, 'sigma': sigma}), Model('line'), Likelihood('gaussian'), data,
                  n_samples=10000, n_chains=3)
samples, chain_samples, fields = sampler.sample_all()   # reloads if this exact configuration has run before

vis = RegressionVisualiser(sampler)
vis.get_traceplots(); vis.get_autocorrelations()
vis.plot_posterior('a', [-2, 2]); vis.show_predictions(domain, 'predictions', '1D')
```

The toolboxes can also be imported directly (`from regression_toolbox.sampler import Sampler`), as in
earlier versions. Define your own model with
`Model.from_expression(name, expression, independent_variables, dependent_variable, parameters)`, or add it
to the shipped list with `add_model(...)`; expressions are parsed by SymPy and compiled to JAX. Data you
already hold as a table goes in through `DataFrameProcessor(name, table, independent_variables, dependent_variable)`.
Multivariate and
mixture priors (for example a log-normal mixture with one mode per Pasquill-Gifford class) are built with
`Parameter(name=[...], prior_select='log_norm', multi_mode=True)`; see the plume notebook.

## Checking a run

A sampler can agree with itself and still be wrong, so every run is checked when it finishes. `sample_all`
saves the split R-hat and effective sample size of each parameter and the number of divergent transitions
in `diagnostics.json`, keeps them in `sampler.diagnostics`, and raises a warning listing anything outside
the usual limits (R-hat above 1.01, effective sample size below 400, any divergence, a single chain).

```python
sampler.diagnostics['parameters']['a']   # {'r_hat': ..., 'ess': ..., 'chain_medians': [...]}
check = sampler.recovery_check()         # can this model, with these priors and this data, find its own parameters?
check['recovered'], check['parameters']['a']
modes = sampler.summarise_modes()        # one row per posterior mode: weight, peak, range, share from each chain
idata = sampler.to_arviz()               # then arviz.loo(idata), arviz.compare(...), posterior predictive plots
```

- `recovery_check` simulates data from the fitted model at known parameter values, fits the model again and
  reports whether the known values come back inside the posterior interval. If they do not, the estimates
  from the real data are not to be trusted either.
- `summarise_modes` is for a posterior with more than one peak, where a single median and interval describe
  a place no draw came from. A mode supplied by one chain only means the chains did not mix between modes.
- `to_arviz` carries the draws, the pointwise log-likelihood and one simulated data set per draw, which is
  what leave-one-out cross-validation and posterior predictive checks need.

## Parameters that differ between experiments

When the data comes from several experiments, sites or days, a parameter can take its own value in each
while the groups share information (partial pooling). The prior on the parameter becomes the prior on its
typical value, the spread between groups is inferred, and a group with little data is pulled towards the
others.

```python
Q = Parameter('Q', prior_select='log_norm').add_prior_param('peak', 1).add_prior_param('scale', 1)
Q.vary_by('experiment', spread=0.5)      # 'experiment' is a column of the data
```

The samples then hold `Q` (the typical value), `Q_spread` and one column per group, such as `Q[day1]`.
Prediction plots over a domain, which has no group column, use the typical value.
Hierarchical models are harder to sample: if the run reports divergent transitions, raise
`Sampler(..., target_accept=0.95)`.

## A Gaussian process on what the model leaves over

`ResidualGP` fits a Gaussian process to the residuals of a fitted physical model and predicts with the two
together, so structure the model cannot represent is learned from the data near where it was measured.

```python
from bayespace import Kernel, ResidualGP

kernel = Kernel({('matern', 'x'): [0]})
kernel.add_kernel_param('matern', 'x', 'length_scale', 1.0).add_kernel_param('matern', 'x', 'nu', 2.5)
combined = ResidualGP(sampler, kernel).train()
combined.score()                         # test error of the model alone and of model plus Gaussian process
combined.predict(domain.points)          # model, residual, mean, std, lower, upper at new points
```

This is a two-stage fit: the model's parameters are not estimated again, so read the combination as a better
predictor and the parameters as before.

## Notebooks

- `notebooks/Bayesian Regression example.ipynb`: lines, polynomials, planes and a nonlinear surface.
- `notebooks/Gaussian Process Regression example.ipynb`: kernels and transformations.
- `notebooks/Case study 1 - Gaussian Plume Modeling.ipynb`: the marine cloud brightening inference.
- `notebooks/Case study 2 - Species Distributions.ipynb`, `Case study 3 - Source Detection of Plume.ipynb`.

The plume case study needs the Great Barrier Reef drone data, which are not distributed with this
repository; its `RawDataProcessor` call expects `data/raw_data/GBR_data.csv` and `GBR_data_summary.csv`.

## Docker

`run_bayespace.ps1` builds a container with the repository and a conda environment and mounts `data/`
and `results/`; attach VS Code with *Dev Containers: Attach to Running Container*. This is the route the
thesis work used and is kept for that reason; `pip install` is the simpler path.

## Layout

| Package | Holds |
|---|---|
| `bayespace` | The main classes of the four toolboxes under one import name |
| `regression_toolbox` | `Model` (equation strings to JAX), `Parameter` (priors, per-group values), `Likelihood`, `Sampler` (NUTS, save and reload, checks), `diagnostics` |
| `gaussian_process_toolbox` | `GP`, `Kernel`, `Transformation` on scikit-learn kernels; `ResidualGP` |
| `data_processing` | `SimDataProcessor`, `RawDataProcessor`, `DataFrameProcessor`, `BoxGridder` (cuboid averaging of field points) |
| `visualisation_toolbox` | `Domain` builders and the `RegressionVisualiser` / `GPVisualiser` plotting |

## Contributing and support

Questions, bug reports and pull requests are welcome: open an issue at
https://github.com/cradsdavis-cell/BayeSpace/issues, and see `CONTRIBUTING.md` for the development
setup and how to propose a change. The API reference builds from the docstrings with
`pip install -e ".[docs]"` and `sphinx-build -b html docs docs/_build`.

## Citing

See `CITATION.cff`.

Davis, S. (2025). *BayeSpace: applying Bayesian statistics to environmental and ecological phenomena.*
PhD thesis, University of Sydney. Software: https://github.com/cradsdavis-cell/BayeSpace (moved from samcd22/BayeSpace in September 2026), release v0.1.0 for
the dispersion analysis.

## Licence

MIT. See `LICENSE`.
