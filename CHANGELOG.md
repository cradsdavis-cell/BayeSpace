# Changelog

## Unreleased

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
