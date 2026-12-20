"""A physical model plus a Gaussian process on what the model leaves over (ResidualGP)."""
import numpy as np
import pandas as pd
import pytest

from data_processing.frame_data_processor import DataFrameProcessor
from gaussian_process_toolbox.kernel import Kernel
from gaussian_process_toolbox.residual_gp import ResidualGP
from regression_toolbox.likelihood import Likelihood
from regression_toolbox.model import Model
from regression_toolbox.parameter import Parameter
from regression_toolbox.sampler import Sampler

NOISE = 0.15


def fitted_line(name, wiggle):
    """A straight-line model fitted to data that is a line plus, optionally, a smooth term the model lacks."""
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 120)
    y = 0.5 * x + 2.0 + wiggle * np.sin(1.5 * x) + NOISE * rng.normal(size=x.size)
    a = Parameter('a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    sampler = Sampler(pd.Series({'a': a, 'b': b}), Model('line'),
                      Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', NOISE),
                      DataFrameProcessor(name, pd.DataFrame({'x': x, 'y': y}), ['x'], 'y'), n_samples=1000, n_chains=2)
    sampler.sample_all()
    return sampler


def matern():
    k = Kernel({('matern', 'x'): [0]})
    k.add_kernel_param('matern', 'x', 'length_scale', 1.0).add_kernel_param('matern', 'x', 'nu', 2.5)
    k.add_kernel_param('matern', 'x', 'length_scale_bounds', (0.05, 100))
    return k


def test_the_gp_learns_what_the_model_leaves_over(workdir):
    sampler = fitted_line('wiggle', wiggle=1.0)
    combined = ResidualGP(sampler, matern()).train()
    score = combined.score()
    assert score['rmse_model'] > 0.6                         # the line alone misses the sine term
    assert score['rmse_combined'] < 0.3                      # the combination is down near the noise
    assert score['coverage'] >= 0.85 and score['n_test'] == 24

    grid = pd.DataFrame({'x': np.linspace(0.5, 9.5, 40)})
    pred = combined.predict(grid)
    truth = 0.5 * grid['x'] + 2.0 + np.sin(1.5 * grid['x'])
    assert list(pred.columns) == ['model', 'residual', 'mean', 'std', 'lower', 'upper']
    assert np.sqrt(np.mean((pred['mean'] - truth) ** 2)) < 0.2
    assert np.allclose(pred['mean'], pred['model'] + pred['residual'])
    assert (pred['std'] > 0).all() and (pred['lower'] < pred['mean']).all()
    assert combined.noise_sd == NOISE                        # taken from the likelihood's fixed sigma

    far = combined.predict(pd.DataFrame({'x': [60.0]}))      # far from any data the GP has nothing to add,
    assert abs(far['residual'][0]) < 0.3                     # so the prediction falls back to the model
    assert far['std'][0] > 3 * pred['std'].mean()            # and says it is less sure


def test_the_gp_adds_nothing_when_the_model_is_right(workdir):
    sampler = fitted_line('no_wiggle', wiggle=0.0)
    score = ResidualGP(sampler, matern()).train().score()
    assert score['rmse_model'] < 0.25
    assert abs(score['rmse_combined'] - score['rmse_model']) < 0.05


def test_it_needs_a_finished_run(workdir):
    a = Parameter('a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    data = pd.DataFrame({'x': np.arange(10.0), 'y': np.arange(10.0)})
    sampler = Sampler(pd.Series({'a': a, 'b': b}), Model('line'),
                      Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 1.0),
                      DataFrameProcessor('unrun', data, ['x'], 'y'), n_samples=10)
    with pytest.raises(Exception, match='has not been run'):
        ResidualGP(sampler, matern())
