"""The checks that make a quiet failure loud: convergence numbers, precision, seeds, recovery."""
import json
import os
import warnings

import jax
import numpy as np
import pandas as pd
import pytest

from data_processing.frame_data_processor import DataFrameProcessor
from data_processing.precision import warn_if_single_precision
from data_processing.sim_data_processor import SimDataProcessor
from regression_toolbox.diagnostics import convergence_summary
from regression_toolbox.likelihood import Likelihood
from regression_toolbox.model import Model
from regression_toolbox.parameter import Parameter
from regression_toolbox.sampler import Sampler
from visualisation_toolbox.domain import Domain


def line_data(n=60, a=2.0, b=1.0, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 10, n)
    return pd.DataFrame({'x': x, 'y': a * x + b + noise * rng.normal(size=n)})


def line_sampler(name, data=None, n_samples=1500, n_chains=3, a_prior=(1, 2)):
    data = line_data() if data is None else data
    a = Parameter('a', prior_select='gaussian').add_prior_param('mu', a_prior[0]).add_prior_param('sigma', a_prior[1])
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    sigma = Parameter('sigma', prior_select='uniform').add_prior_param('low', 0.0001).add_prior_param('high', 5)
    processor = DataFrameProcessor(name, data, ['x'], 'y', train_test_split=1.0)
    return Sampler(pd.Series({'a': a, 'b': b, 'sigma': sigma}), Model('line'), Likelihood('gaussian'), processor,
                   n_samples=n_samples, n_chains=n_chains, p_warmup=0.5)


def test_every_run_saves_its_convergence_numbers(workdir):
    sampler = line_sampler('diag')
    with warnings.catch_warnings():
        warnings.simplefilter('error')          # a healthy run raises no warning
        sampler.sample_all()
    d = sampler.diagnostics
    assert set(d['parameters']) == {'a', 'b', 'sigma'}
    for p in d['parameters'].values():
        assert 0.99 < p['r_hat'] < 1.01 and p['ess'] > 400 and len(p['chain_medians']) == 3
    assert d['divergences'] == 0 and d['n_chains'] == 3 and d['warnings'] == []
    saved = json.load(open(os.path.join(sampler.results_path, f'instance_{sampler.instance}', 'diagnostics.json')))
    assert saved['parameters']['a']['r_hat'] == pytest.approx(d['parameters']['a']['r_hat'])

    again = line_sampler('diag')                # the same run, loaded from disk, is checked again
    again.sample_all()
    assert again.data_exists and again.diagnostics['parameters']['a']['ess'] == pytest.approx(d['parameters']['a']['ess'])


def test_a_short_run_is_flagged(workdir):
    sampler = line_sampler('short', n_samples=60, n_chains=1)
    with pytest.warns(RuntimeWarning, match='convergence checks flagged'):
        sampler.sample_all()
    text = ' '.join(sampler.diagnostics['warnings'])
    assert 'only one chain' in text and 'effective sample size' in text


def fake_chains(columns, n_chains=3, n=500):
    frames = []
    for c in range(n_chains):
        frame = pd.DataFrame({k: v[c] for k, v in columns.items()})
        frame['chain'], frame['sample_index'] = c + 1, np.arange(1, n + 1)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_chains_that_disagree_are_flagged():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(3, 500))
    split = good + np.array([[0.0], [0.0], [6.0]])          # the third chain sits in another mode
    stuck = np.ones((3, 500))
    diverging = np.zeros((3, 500), dtype=bool)
    diverging[1, :7] = True
    d = convergence_summary(fake_chains({'good': good, 'split': split, 'stuck': stuck}), diverging)
    assert d['parameters']['good']['r_hat'] < 1.01
    assert d['parameters']['split']['r_hat'] > 1.5
    assert d['divergences'] == 7
    text = ' '.join(d['warnings'])
    assert 'split: R-hat' in text and 'stuck: every draw is identical' in text and '7 divergent' in text
    assert 'good' not in text


def test_double_precision_is_the_default():
    assert jax.config.jax_enable_x64
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        warn_if_single_precision('test')        # silent in 64-bit
    jax.config.update('jax_enable_x64', False)
    try:
        with pytest.warns(RuntimeWarning, match='32-bit'):
            warn_if_single_precision('test')
    finally:
        jax.config.update('jax_enable_x64', True)


def simulate(name, seed):
    model = Model('line').add_fixed_model_param('a', 1.0).add_fixed_model_param('b', 5.0)
    dom = Domain(1, 'linear').add_domain_param('min', 0).add_domain_param('max', 1).add_domain_param('n_points', 50)
    dom.build_domain()
    sdp = SimDataProcessor(name, model, dom, noise_dist='gaussian', noise_level=0.5, plot_data=False,
                           train_test_split=1.0, seed=seed)
    return sdp.process_data()[0]['y'].to_numpy(), sdp.get_construction()


def test_a_seed_makes_simulated_data_repeatable(workdir):
    y1, c1 = simulate('seed_a', 7)
    y2, _ = simulate('seed_b', 7)
    y3, _ = simulate('seed_c', 8)
    _, c_none = simulate('seed_d', None)
    assert np.array_equal(y1, y2) and not np.array_equal(y1, y3)
    assert c1['seed'] == 7 and 'seed' not in c_none     # unseeded data keeps the record it had before


def test_recovery_check_passes_when_the_model_can_find_its_parameters(workdir):
    sampler = line_sampler('recover', n_samples=1000)
    sampler.sample_all()
    result = sampler.recovery_check(interval=0.99, seed=1)
    assert result['recovered'] is True
    for name in ('a', 'b', 'sigma'):
        entry = result['parameters'][name]
        assert entry['lower'][0] <= entry['truth'] <= entry['upper'][0] and entry['coverage'] == 1.0
    assert abs(result['parameters']['a']['truth'] - 2.0) < 0.1      # simulated from the posterior medians
    folder = os.path.join(sampler.results_path, f'instance_{sampler.instance}')
    assert os.path.exists(os.path.join(folder, 'recovery_check.json'))
    assert os.path.isdir(os.path.join(folder, 'recovery_check', 'repeat_1'))
    assert line_sampler('recover', n_samples=1000).data_exists      # the refit's folder does not hide the saved run


def test_recovery_check_fails_when_it_cannot(workdir):
    # the prior pins the slope near 1, so data simulated with a slope of 3 cannot give 3 back
    sampler = line_sampler('no_recover', data=line_data(a=1.0), n_samples=600, a_prior=(1, 0.01))
    sampler.sample_all()
    result = sampler.recovery_check(truth={'a': 3.0}, n_repeats=2, seed=1)
    assert result['recovered'] is False
    assert result['parameters']['a']['covered'] == [False, False] and result['parameters']['a']['coverage'] == 0.0
    assert result['parameters']['a']['truth'] == 3.0


def test_order_of_magnitude_applies_to_negative_values(workdir):
    # the slope is -30, set as -3 in units of 10**1. Up to v0.2.0 a negative draw reached the model
    # unscaled while the saved samples were scaled, so this fit reported a slope near -300.
    data = line_data(a=-30.0, noise=1.0)
    a = Parameter('a', prior_select='gaussian', order=1).add_prior_param('mu', -2).add_prior_param('sigma', 2)
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    sampler = Sampler(pd.Series({'a': a, 'b': b}), Model('line'),
                      Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 1.0),
                      DataFrameProcessor('negative', data, ['x'], 'y', train_test_split=1.0), n_samples=2000, n_chains=3)
    samples, _, _ = sampler.sample_all()
    assert abs(samples['a'].median() + 30.0) < 0.5


def test_a_model_from_an_expression_with_a_long_variable_name(workdir):
    rng = np.random.default_rng(3)
    t = np.linspace(0, 5, 50)
    data = pd.DataFrame({'time': t, 'conc': 4.0 * np.exp(-0.8 * t) + 0.05 * rng.normal(size=t.size)})
    model = Model.from_expression('decay', 'amp*exp(-rate*time)', ['time'], 'conc', ['amp', 'rate'])
    amp = Parameter('amp', prior_select='uniform').add_prior_param('low', 0.1).add_prior_param('high', 10)
    rate = Parameter('rate', prior_select='uniform').add_prior_param('low', 0.01).add_prior_param('high', 5)
    sampler = Sampler(pd.Series({'amp': amp, 'rate': rate}), model,
                      Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 0.05),
                      DataFrameProcessor('decay', data, ['time'], 'conc', train_test_split=1.0), n_samples=800, n_chains=3)
    samples, _, _ = sampler.sample_all()
    assert abs(samples['amp'].median() - 4.0) < 0.2 and abs(samples['rate'].median() - 0.8) < 0.05
    assert sampler.get_construction()['model']['model_select'] == 'decay'
    assert 'decay' not in json.load(open(os.path.join(os.path.dirname(__import__('regression_toolbox').__file__), 'models.json')))
