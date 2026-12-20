import jax.numpy as jnp
import numpy as np
import pytest
from regression_toolbox.likelihood import Likelihood

ALL = ['gaussian', 'gaussian_fixed_sigma', 'gaussian_percentage_error',
       'gamma', 'gamma_fixed_sigma', 'gamma_percentage_error',
       'truncated_normal', 'truncated_normal_fixed_sigma', 'truncated_normal_percentage_error',
       'uniform', 'uniform_fixed_sigma', 'uniform_percentage_error']
MU = jnp.array([1.0, 2.0, 4.0])
PARAMS = {'sigma': 0.5, 'error': 0.1}


@pytest.mark.parametrize('select', ALL)
def test_every_likelihood_gives_a_finite_density_at_the_model_value(select):
    lik = Likelihood(select)
    if select.endswith('fixed_sigma'):
        lik.add_likelihood_param('sigma', 0.5)   # fixed on the likelihood, not inferred
    dist = lik.get_likelihood_function()(MU, PARAMS)
    lp = np.asarray(dist.log_prob(MU))
    assert lp.shape == (3,) and np.all(np.isfinite(lp))


def test_gaussian_likelihoods_centre_on_the_model_with_the_stated_spread():
    f = lambda s: Likelihood(s).get_likelihood_function()(MU, PARAMS)
    np.testing.assert_allclose(f('gaussian').mean, MU)
    np.testing.assert_allclose(f('gaussian').scale, 0.5)
    np.testing.assert_allclose(f('gaussian_percentage_error').scale, 0.1 * MU, rtol=1e-6)


def test_unknown_likelihood_is_rejected():
    with pytest.raises(ValueError):
        Likelihood('cauchy').get_likelihood_function()
