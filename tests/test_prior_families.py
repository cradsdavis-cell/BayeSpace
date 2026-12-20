import jax.numpy as jnp
import numpy as np
import pytest
from regression_toolbox.parameter import Parameter


def build(family, **hyper):
    p = Parameter(name='theta', prior_select=family)
    for k, v in hyper.items():
        p.add_prior_param(k, v)
    return p.get_prior_function()


@pytest.mark.parametrize('family, hyper, inside', [
    ('gaussian', dict(mu=1.0, sigma=2.0), 0.5),
    ('gamma', dict(alpha=2.0, beta=3.0), 0.5),
    ('gamma', dict(mu=2.0, sigma=1.0), 1.5),
    ('uniform', dict(low=0.0, high=3.0), 1.0),
    ('log_norm', dict(mu=2.0, sigma=0.5), 2.0),
    ('exponential', dict(rate=2.0), 0.5),
    ('beta', dict(alpha=2.0, beta=5.0), 0.3),
])
def test_every_prior_family_builds_and_has_finite_density(family, hyper, inside):
    dist = build(family, **hyper)
    assert np.isfinite(float(dist.log_prob(jnp.array(inside))))


def grid_moments(dist, lo, hi, n=200001):
    x = np.linspace(lo, hi, n)
    p = np.exp(np.asarray(dist.log_prob(jnp.array(x))))
    p /= np.trapezoid(p, x)
    mean = np.trapezoid(x * p, x)
    return mean, np.sqrt(np.trapezoid((x - mean) ** 2 * p, x)), x[np.argmax(p)]


def test_gamma_set_by_mean_and_sd_has_that_mean_and_sd():
    mean, sd, _ = grid_moments(build('gamma', mu=2.0, sigma=1.0), 1e-6, 20)
    assert abs(mean - 2.0) < 1e-3 and abs(sd - 1.0) < 1e-3


def test_log_normal_set_by_mean_and_sd_has_that_mean_and_sd():
    mean, sd, _ = grid_moments(build('log_norm', mu=2.0, sigma=0.5), 1e-6, 20)
    assert abs(mean - 2.0) < 1e-3 and abs(sd - 0.5) < 1e-3


def test_log_normal_set_by_mode_peaks_at_that_mode():
    # 'scale' is the variance of log(x) in the mode-and-scale form, as in the plume paper's priors
    _, _, mode = grid_moments(build('log_norm', peak=0.3, scale=0.1), 1e-6, 5)
    assert abs(mode - 0.3) < 1e-3


def test_bivariate_log_normal_set_by_mode_peaks_at_that_mode():
    p = Parameter(name=['I_y', 'I_z'], prior_select='log_norm')
    p.add_prior_param('peak', [0.22, 0.2]).add_prior_param('scale', [[0.01, 0.0], [0.0, 0.01]])
    dist = p.get_prior_function()
    g = np.linspace(0.05, 0.5, 451)
    X, Y = np.meshgrid(g, g, indexing='ij')
    lp = np.asarray(dist.log_prob(jnp.stack([X.ravel(), Y.ravel()], axis=1))).reshape(X.shape)
    i, j = np.unravel_index(np.argmax(lp), lp.shape)
    assert abs(g[i] - 0.22) < 2e-3 and abs(g[j] - 0.2) < 2e-3
