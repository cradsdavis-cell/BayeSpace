"""The single import name, the shipped models and the summary file."""
import json
import os

import numpy as np
import pandas as pd
import pytest


def test_one_import_name_gives_the_main_classes():
    import bayespace
    from regression_toolbox.sampler import Sampler
    assert bayespace.Sampler is Sampler                      # the same classes, not copies
    assert bayespace.__version__ not in ('', 'unknown')
    for name in bayespace.__all__:
        assert hasattr(bayespace, name), name


def test_placeholder_models_are_gone_and_the_rest_still_build():
    import regression_toolbox
    from bayespace import Model
    models = json.load(open(os.path.join(os.path.dirname(regression_toolbox.__file__), 'models.json')))
    assert 'test' not in models and 'test2' not in models and len(models) == 33
    for name in models:
        Model(name)                                          # every shipped expression still parses
    with pytest.raises(Exception, match='does not exist'):
        Model('test')
    replacement = Model.from_expression('test', 'a*x', ['x'], 'y', ['a'])
    assert np.allclose(replacement.get_model()({'a': 3.0}, pd.DataFrame({'x': [1.0, 2.0]})), [3.0, 6.0])


def test_the_summary_file_carries_the_convergence_numbers(workdir):
    import matplotlib
    matplotlib.use('Agg')
    from bayespace import DataFrameProcessor, Likelihood, Model, Parameter, RegressionVisualiser, Sampler
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 60)
    data = pd.DataFrame({'x': x, 'y': 2.0 * x + 1.0 + 0.2 * rng.normal(size=x.size)})
    a = Parameter('a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    sampler = Sampler(pd.Series({'a': a, 'b': b}), Model('line'),
                      Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 0.2),
                      DataFrameProcessor('summary', data, ['x'], 'y'), n_samples=600, n_chains=2)
    sampler.sample_all()
    summary = RegressionVisualiser(sampler).get_summary()
    assert set(summary['convergence']['parameters']) == {'a', 'b'}
    assert summary['convergence']['divergences'] == 0 and 'RMSE' in summary
    saved = json.load(open(os.path.join(sampler.results_path, f'instance_{sampler.instance}', 'summary.json')))
    assert saved['convergence']['parameters']['a']['r_hat'] == pytest.approx(sampler.diagnostics['parameters']['a']['r_hat'])
