# Changelog

## v0.3.0 (2026-12-22)

New:

- **Convergence checks on every run.** `Sampler.sample_all` computes the split R-hat and effective sample
  size of each parameter and counts divergent transitions, saves them as `diagnostics.json`, keeps them in
  `sampler.diagnostics` and raises a `RuntimeWarning` listing anything outside the usual limits (R-hat above
  1.01, effective sample size below 400, any divergence, a single chain). Runs saved by earlier versions are
  checked when they are loaded. The visualiser's `summary.json` carries the same numbers.
- **`Sampler.recovery_check`** simulates data from the fitted model at known parameter values, fits the model
  to it again and reports whether the known values come back.
- **`Sampler.summarise_modes`** describes a multi-modal posterior mode by mode: weight, peak, range and how
  much of each mode every chain supplied.
- **`Sampler.to_arviz`** (optional extra `bayespace[arviz]`) exports the draws, the pointwise log-likelihood
  and posterior predictive draws for leave-one-out cross-validation and model comparison. Works with ArviZ
  0.x and 1.x. `Sampler.pointwise` returns the same arrays without ArviZ.
- **Partial pooling: `Parameter.vary_by(column)`** lets a parameter take its own value in each experiment,
  site or day while the groups share information.
- **`ResidualGP`** fits a Gaussian process to the residuals of a fitted model and predicts with both.
- **`Model.from_expression`** defines a model in a script without writing to the installed `models.json`.
- **`DataFrameProcessor`** takes a table already in memory.
- **`SimDataProcessor(seed=...)`** makes simulated noise repeatable. Without a seed nothing changes.
- **`Sampler(target_accept=...)`**, the standard remedy for divergent transitions.
- **`import bayespace`** now works: the main classes under one name. The toolbox imports are unchanged.
- A workflow that publishes the API reference to GitHub Pages.
- Packaging: the licence is declared as an SPDX expression (setuptools 77 or later), ahead of the
  February 2027 cut-off for the old form.

Changes to defaults and behaviour:

- **64-bit by default.** Importing BayeSpace switches JAX to 64-bit floats; set `BAYESPACE_X64=0` to keep
  32-bit. Draws differ in the last digits from 32-bit runs. Saved runs reload unchanged.
- **Fix:** a parameter with a non-zero `order` whose draw was negative reached the model unscaled, while the
  saved samples were scaled by `10**order`. Positive parameters, and any parameter with `order=0`, were not
  affected.
- **Fix:** a dependent variable whose name is longer than one character (`'conc'`) was looked up by its
  first letter. A parameter whose name merely contains `and` (`'band'`) was treated as a joint parameter.
- **Removed** the placeholder models `test` (`a*x`) and `test2` (`a*x^3 + b*x^2`) from `models.json`. If you
  used one, rebuild it with `Model.from_expression('test', 'a*x', ['x'], 'y', ['a'])`.
- Tests: 71 (was 45).

Earlier in this cycle:

Two fixes change results for new runs (saved data and saved runs reload unchanged; `v0.1.0` stays the
version to reproduce earlier work):

- **Fix:** `SimDataProcessor` with `noise_dist='gaussian'` drew noise with standard deviation
  `noise_level**2` (or `(noise_percentage*mu)**2`), not the documented `noise_level` (or
  `noise_percentage*mu`). With `noise_level=1` nothing changes; otherwise simulated datasets made with
  v0.2.0 or earlier carry different noise from the level stated. Now as documented, with tests.
- **Fix:** a univariate log-normal prior set by `mu` and `sigma` (its mean and standard deviation) took
  the square root of the log-scale twice, so its width was wrong: too wide when the standard deviation
  of log(x) is below 1 (mean 2 and sd 0.5 gave mean 2.19 and sd 1.12), too narrow above it. The
  multivariate, `loc`/`scale` and `peak`/`scale` forms were not affected.

Other changes:

- `Sampler` runs chains sequentially when JAX has fewer devices than chains, which is what NumPyro fell
  back to anyway, so the draws are identical and the warning is gone.
- Pandas deprecation warnings removed (`inplace=` calls; series holding arrays or strings are made object
  series explicitly, as pandas did implicitly).
- Tests: 45 (was 11), now covering the Gaussian process module (fit, prediction, save and reload, kernels
  on separate inputs, transformations), every prior family and likelihood, and the simulated noise.
- CI: Python 3.13 added; a docs job builds the Sphinx API reference with warnings treated as errors.
- **Fix:** default data and results folders. v0.2.0 changed the defaults from `'/data'` to `'data'` but
  kept `os.getcwd() + path`, so a run from `project/` wrote to `projectdata/` and `projectresults/`. Paths
  are now joined to the working directory with `os.path.join`; a leading slash is still accepted, so
  v0.1.0-style `'/data'` arguments behave as before. The v0.2.0 note below ("not `/data` at the filesystem
  root") was wrong: v0.1.0 already wrote under the working directory. The round-trip test now checks the
  exact folder.
- **Fix:** `RawDataProcessor` saved and reloaded processed data under a hard-coded `data/` and ignored
  `data_path`; it now uses `data_path`.
- Notebooks no longer change directory to the Docker paths `/PhD_project` or `/BayeSpace`; they run from a
  `pip install`.
- Docs: `sphinx-autodoc-typehints` added to the `docs` extra (the build failed without it); the index
  page has an introduction in place of the Sphinx placeholder.
- `CONTRIBUTING.md` and `CITATION.cff` added.

## v0.2.0 (2026-09-16)

Repository moved to https://github.com/cradsdavis-cell/BayeSpace; samcd22/BayeSpace is the frozen original.
Packaging, tests and fixes. No change to the models, priors or sampler configuration of v0.1.0; a
v0.1.0 run reloads unchanged.

- `pyproject.toml`: `pip install` works; the four packages install from `app/` with `models.json` as package data.
- MIT licence.
- Tests (`pytest`) and a GitHub Actions workflow on Python 3.10 and 3.12.
- **Fix:** the six-mode equal-peak log-normal mixture prior failed under current JAX with
  `TracerBoolConversionError`, because its root finding ran inside the traced model. `Sampler` now builds
  every prior at construction, outside any trace.
- **Fix:** `BoxGridder` rebuilt its whole output table once per input point; gridding is now vectorised and
  linear in the number of points, with identical output (tested against the original algorithm).
- **Fix:** AIC was `2k - ln L`; now `2k - 2 ln L` in both the regression and Gaussian-process visualisers.
- **Fix:** the `numpyencoder` dependency broke on NumPy 2 (`np.float_` removed); replaced by
  `data_processing.json_encoder.NumpyEncoder`.
- **Change:** default `data_path` and results paths are `data/` and `results/` under the working directory,
  not `/data` and `/results` at the filesystem root.
- **Fix:** `from jaxlib.xla_extension import ArrayImpl` fails on jaxlib 0.6 and later; replaced by the public `jax.Array`.
- `Sampler.sample_all(resample=True)` forces a fresh run instead of reloading a matching saved instance.
- Removed `old_code/` and the committed Sphinx build from the tree (both remain in history).

## v0.1.0 (2026-03-16, commit db20200)

The framework as used for the thesis and for the marine cloud brightening dispersion paper.
