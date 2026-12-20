"""The per-mode summary of a multi-modal posterior, and the export to ArviZ."""
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from data_processing.frame_data_processor import DataFrameProcessor
from regression_toolbox.diagnostics import summarise_modes
from regression_toolbox.likelihood import Likelihood
from regression_toolbox.model import Model
from regression_toolbox.parameter import Parameter
from regression_toolbox.sampler import Sampler


def chains_from(draws, n_chains=4):
    frame = pd.DataFrame(draws)
    n = len(frame) // n_chains
    frame = frame.iloc[:n * n_chains].copy()
    frame['chain'] = np.repeat(np.arange(1, n_chains + 1), n)
    frame['sample_index'] = np.tile(np.arange(1, n + 1), n_chains)
    return frame


def test_two_modes_are_found_with_their_weights():
    rng = np.random.default_rng(0)
    n = 8000
    in_first = rng.random(n) < 0.7
    q = np.where(in_first, rng.normal(2.0, 0.1, n), rng.normal(5.0, 0.2, n))        # source strength
    h = np.where(in_first, rng.normal(10.0, 0.5, n), rng.normal(30.0, 1.0, n))      # release height
    table = summarise_modes(chains_from({'Q': q, 'H': h}))
    assert len(table) == 2 and list(table['mode']) == [1, 2]
    assert table['weight'].sum() == pytest.approx(1.0)
    assert abs(table.loc[0, 'weight'] - 0.7) < 0.02 and abs(table.loc[1, 'weight'] - 0.3) < 0.02
    assert abs(table.loc[0, 'Q'] - 2.0) < 0.1 and abs(table.loc[0, 'H'] - 10.0) < 0.5
    assert abs(table.loc[1, 'Q'] - 5.0) < 0.2 and abs(table.loc[1, 'H'] - 30.0) < 1.0
    assert table.loc[0, 'Q_lower'] < 2.0 < table.loc[0, 'Q_upper'] < 3.0            # the range is within the mode
    # the pooled median is in neither mode: this is what the summary is for
    assert not (table.loc[0, 'H_lower'] <= np.median(h) + 5 <= table.loc[0, 'H_upper'])
    assert all(abs(share - 0.25) < 0.05 for share in table.loc[0, 'chains'].values())  # every chain visits it


def test_one_mode_stays_one_mode():
    rng = np.random.default_rng(1)
    table = summarise_modes(chains_from({'a': rng.normal(1.0, 0.3, 6000), 'b': rng.lognormal(0.0, 0.5, 6000)}))
    assert len(table) == 1 and table.loc[0, 'weight'] == pytest.approx(1.0)


def test_a_mode_only_one_chain_found_is_visible():
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 0.2, 4000)
    x[3000:] += 8.0                                         # the fourth chain is stuck in a second mode
    table = summarise_modes(chains_from({'x': x}))
    assert len(table) == 2
    assert table.loc[1, 'chains'][4] == pytest.approx(1.0) and table.loc[1, 'chains'][1] == 0.0


def bimodal_sampler():
    # y = a**2 * x: the data cannot tell a = 2 from a = -2
    rng = np.random.default_rng(5)
    x = np.linspace(1, 5, 40)
    data = pd.DataFrame({'x': x, 'y': 4.0 * x + 0.5 * rng.normal(size=x.size)})
    model = Model.from_expression('square_slope', 'a**2*x', ['x'], 'y', ['a'])
    a = Parameter('a', prior_select='uniform').add_prior_param('low', -5).add_prior_param('high', 5)
    return Sampler(pd.Series({'a': a}), model, Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 0.5),
                   DataFrameProcessor('bimodal', data, ['x'], 'y', train_test_split=1.0), n_samples=1000, n_chains=6)


def test_a_sampled_two_mode_posterior(workdir):
    sampler = bimodal_sampler()
    with pytest.warns(RuntimeWarning, match='R-hat'):        # chains settle in different modes, and the run says so
        sampler.sample_all()
    table = sampler.summarise_modes()
    assert len(table) == 2
    assert sorted(round(abs(v), 1) for v in table['a']) == [2.0, 2.0] and table['a'].prod() < 0
    assert os.path.exists(os.path.join(sampler.results_path, f'instance_{sampler.instance}', 'modes.csv'))


def line_run(name, model_name='line'):
    rng = np.random.default_rng(0)
    x = np.linspace(0, 10, 50)
    data = pd.DataFrame({'x': x, 'y': 2.0 * x + 1.0 + 0.3 * rng.normal(size=x.size)})
    a = Parameter('a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    sigma = Parameter('sigma', prior_select='uniform').add_prior_param('low', 0.0001).add_prior_param('high', 5)
    params = {'a': a, 'b': b, 'sigma': sigma}
    model = Model('line')
    if model_name == 'flat':                                # the same data without a slope: a worse model
        model = Model.from_expression('flat', 'b + 0*x', ['x'], 'y', ['b'])
        del params['a']
    sampler = Sampler(pd.Series(params), model, Likelihood('gaussian'),
                      DataFrameProcessor(name, data, ['x'], 'y', train_test_split=1.0), n_samples=1000, n_chains=2)
    sampler.sample_all()
    return sampler, data


def test_pointwise_log_likelihood_matches_a_hand_calculation(workdir):
    sampler, data = line_run('pointwise')
    log_lik, simulated = sampler.pointwise(predictive=True)
    assert log_lik.shape == (2, 1000, 50) and simulated.shape == (2, 1000, 50)
    first = sampler.chain_samples.sort_values(['chain', 'sample_index']).iloc[0]
    by_hand = stats.norm.logpdf(data['y'], first['a'] * data['x'] + first['b'], first['sigma'])
    assert np.allclose(log_lik[0, 0], by_hand, rtol=1e-6)
    resid = simulated - (2.0 * data['x'].to_numpy() + 1.0)
    assert abs(resid.std() - 0.3) < 0.05                    # simulated data has the noise the fit found


def test_arviz_export_supports_loo_and_model_comparison(workdir):
    az = pytest.importorskip('arviz')
    sampler, data = line_run('arviz_line')
    idata = sampler.to_arviz()
    for group in ('posterior', 'sample_stats', 'observed_data', 'log_likelihood', 'posterior_predictive'):
        assert (group in idata.children) if hasattr(idata, 'children') else hasattr(idata, group), group
    posterior = idata['posterior']
    assert set(posterior.data_vars) == {'a', 'b', 'sigma'}
    assert posterior['a'].shape == (2, 1000)
    assert float(posterior['a'].median()) == pytest.approx(sampler.samples['a'].median(), rel=1e-6)
    assert idata['log_likelihood']['y'].shape == (2, 1000, 50)
    assert np.allclose(idata['observed_data']['y'].values, data['y'])

    def elpd(run):
        result = az.loo(run.to_arviz())
        return float(result.elpd if hasattr(result, 'elpd') else result.elpd_loo)   # ArviZ 1.x, then 0.x

    flat, _ = line_run('arviz_flat', 'flat')
    assert np.isfinite(elpd(sampler)) and elpd(sampler) > elpd(flat) + 50   # the slope predicts held-out points far better

    bare = sampler.to_arviz(log_likelihood=False, posterior_predictive=False)
    names = set(bare.children) if hasattr(bare, 'children') else set(bare.groups())
    assert 'posterior' in names and 'log_likelihood' not in names and 'posterior_predictive' not in names
