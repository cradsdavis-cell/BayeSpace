"""A parameter that varies by group, with the groups sharing information (Parameter.vary_by)."""
import numpy as np
import pandas as pd
import pytest

from data_processing.frame_data_processor import DataFrameProcessor
from regression_toolbox.likelihood import Likelihood
from regression_toolbox.model import Model
from regression_toolbox.parameter import Parameter
from regression_toolbox.sampler import Sampler

SLOPES = {'day1': 1.5, 'day2': 2.0, 'day3': 2.5, 'day4': 3.0, 'day5': 2.2}
POINTS = {'day1': 30, 'day2': 30, 'day3': 30, 'day4': 30, 'day5': 3}       # day5 has almost no data


def experiments(noise=0.4, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for day, slope in SLOPES.items():
        x = np.linspace(0.5, 5, POINTS[day])
        frames.append(pd.DataFrame({'x': x, 'y': slope * x + 1.0 + noise * rng.normal(size=x.size), 'day': day}))
    return pd.concat(frames, ignore_index=True)


def fit(name, data, pooled=True, scale='log', n_samples=1500):
    a = Parameter('a', prior_select='log_norm').add_prior_param('peak', 2).add_prior_param('scale', 1)
    if pooled:
        a.vary_by('day', spread=0.5, scale=scale)
    b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    sampler = Sampler(pd.Series({'a': a, 'b': b}), Model('line'),
                      Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 0.4),
                      DataFrameProcessor(name, data, ['x'], 'y', train_test_split=1.0), n_samples=n_samples, n_chains=3, target_accept=0.95 if pooled else 0.8)
    sampler.sample_all()
    return sampler


@pytest.mark.parametrize('scale', ['log', 'linear'])
def test_each_group_gets_its_own_value(workdir, scale):
    sampler = fit(f'pooled_{scale}', experiments(), scale=scale)
    samples = sampler.samples
    assert list(samples.columns) == ['a', 'b', 'a_spread', 'a[day1]', 'a[day2]', 'a[day3]', 'a[day4]', 'a[day5]']
    for day in ('day1', 'day2', 'day3', 'day4'):
        assert abs(samples[f'a[{day}]'].median() - SLOPES[day]) < 0.15, day
    assert 1.8 < samples['a'].median() < 2.7                 # the typical slope across days
    assert samples['a_spread'].median() > 0.1                # the days differ, and the fit sees it
    assert abs(samples['b'].median() - 1.0) < 0.3            # the shared intercept
    assert set(sampler.diagnostics['parameters']) == set(samples.columns)
    assert sampler.get_construction()['inference_params'][0]['vary_by'] == {'group': 'day', 'spread': 0.5, 'scale': scale}


def test_a_group_with_little_data_borrows_from_the_others(workdir):
    data = experiments()
    pooled = fit('borrow', data).samples['a[day5]']
    # the same three points fitted on their own, with the same prior and the intercept known
    alone_data = data[data['day'] == 'day5'].drop(columns='day').reset_index(drop=True)
    alone = fit('alone', alone_data, pooled=False).samples['a']
    width = lambda s: s.quantile(0.95) - s.quantile(0.05)
    assert width(pooled) < 0.8 * width(alone)                # narrower: the other days inform it
    assert abs(pooled.median() - 2.2) < 0.4


def test_rows_without_the_group_column_use_the_typical_value(workdir):
    sampler = fit('rows', experiments(), n_samples=600)
    medians = {c: float(sampler.samples[c].median()) for c in sampler.samples.columns}
    grid = pd.DataFrame({'x': [1.0, 2.0]})
    assert float(sampler._row_params(medians, grid)['a']) == medians['a']
    by_day = pd.DataFrame({'x': [1.0, 1.0], 'day': ['day4', 'day1']})
    values = np.asarray(sampler._row_params(medians, by_day)['a'])
    assert values[0] == pytest.approx(medians['a[day4]']) and values[1] == pytest.approx(medians['a[day1]'])
    log_lik = sampler.pointwise()                            # the checks built on the samples work for pooled runs
    assert log_lik.shape == (3, 600, len(sampler.training_data)) and np.isfinite(log_lik).all()
    import matplotlib
    matplotlib.use('Agg')
    from visualisation_toolbox.visualiser import RegressionVisualiser
    assert float(RegressionVisualiser(sampler).RMSE) < 0.6   # the test error uses each row's own group (noise is 0.4)


def test_misuse_is_refused(workdir):
    data = experiments()
    with pytest.raises(Exception, match="no such column"):
        a = Parameter('a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2).vary_by('site')
        b = Parameter('b', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
        Sampler(pd.Series({'a': a, 'b': b}), Model('line'), Likelihood('gaussian_fixed_sigma').add_likelihood_param('sigma', 0.4),
                DataFrameProcessor('misuse', data, ['x'], 'y', train_test_split=1.0))
    with pytest.raises(ValueError, match="scale must be"):
        Parameter('a').vary_by('day', scale='cubic')
    with pytest.raises(ValueError, match="joint"):
        Parameter(['a', 'b']).vary_by('day')
    plain = Parameter('a', prior_select='gaussian').add_prior_param('mu', 1).add_prior_param('sigma', 2)
    assert 'vary_by' not in plain.get_construction()         # runs saved before vary_by existed still match
