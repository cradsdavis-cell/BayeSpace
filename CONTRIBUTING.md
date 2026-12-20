# Contributing to BayeSpace

Thanks for using BayeSpace. Questions, bug reports and pull requests are all welcome.

## Getting help and reporting problems

Open an issue at https://github.com/cradsdavis-cell/BayeSpace/issues. For a bug, include:

- what you ran (the smallest script that shows the problem, if you can cut it down),
- what you expected and what happened, with the full traceback,
- your Python version and the output of `pip show bayespace jax numpyro`.

If your data cannot be shared, a simulated dataset from `SimDataProcessor` that reproduces the problem is
just as useful.

## Development setup

```bash
git clone https://github.com/cradsdavis-cell/BayeSpace.git
cd BayeSpace
pip install -e ".[test,docs]"
pytest
```

The tests run in a temporary working directory, so they never touch your own `data/` or `results/`.
To build the API documentation: `sphinx-build -b html docs docs/_build`.

## Pull requests

1. Open an issue first for anything larger than a small fix, so we can agree the approach.
2. Branch from `main`, keep each pull request to one change, and add a test that fails without it.
3. Run `pytest` before pushing; continuous integration runs the same suite on Python 3.10, 3.12 and 3.13.
4. Add a line to `CHANGELOG.md` under "Unreleased".

New forward models can be registered at runtime with `regression_toolbox.model.add_model`; a model only
belongs in the shipped `models.json` if it is generally useful.

## Conduct

Be kind and constructive. Harassment or personal attacks are not acceptable in issues, pull requests or
any other project space; report problems to the maintainer, Samuel Davis, through GitHub.
