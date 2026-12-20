import os
import numpy as np
import pytest
from regression_toolbox.model import Model
from visualisation_toolbox.domain import Domain
from data_processing.sim_data_processor import SimDataProcessor
from gaussian_process_toolbox.kernel import Kernel
from gaussian_process_toolbox.gaussian_processor import GP
from gaussian_process_toolbox.transformation import Transformation
from sklearn.gaussian_process.kernels import Matern, RBF, Product


def line_data(name='gp_line', noise_level=0.3):
    np.random.seed(0)
    model = Model('line').add_fixed_model_param('a', 0.5).add_fixed_model_param('b', 2.0)
    dom = Domain(1, 'linear').add_domain_param('min', 0).add_domain_param('max', 10).add_domain_param('n_points', 60)
    dom.build_domain()
    return SimDataProcessor(name, model, dom, noise_dist='gaussian', noise_level=noise_level, plot_data=False)


def matern_1d():
    k = Kernel({('matern', 'x'): [0]})
    k.add_kernel_param('matern', 'x', 'length_scale', 1.0)
    k.add_kernel_param('matern', 'x', 'nu', 2.5)
    k.add_kernel_param('matern', 'x', 'length_scale_bounds', (0.01, 100))
    return k


def test_gp_fits_a_noisy_line_and_saves_the_run(workdir):
    gp = GP(line_data(), matern_1d(), transformation=Transformation('identity'),
            uncertainty_method='constant', uncertainty_params={'constant_error': 0.3})
    gp.train()
    run = os.path.join(gp.results_path, f'instance_{gp.instance}')
    assert os.path.exists(os.path.join(run, 'gaussian_process_model.pkl'))
    assert os.path.exists(os.path.join(run, 'results.json'))
    assert os.path.abspath(gp.results_path) == os.path.join(str(workdir), 'results', 'gaussian_process_results', 'gp_line')

    x = np.linspace(1, 9, 9).reshape(-1, 1)
    mean, std, lower, upper = gp.predict(x)
    truth = 0.5 * x.ravel() + 2.0
    assert np.sqrt(np.mean((mean - truth) ** 2)) < 0.3   # recovers the line well inside the noise
    assert np.all(std > 0) and np.all(lower < mean) and np.all(mean < upper)
    assert gp._get_training_results()['testing_r2'] > 0.9


def test_gp_reloads_a_saved_model_instead_of_refitting(workdir):
    args = dict(transformation=Transformation('identity'), uncertainty_method='constant',
                uncertainty_params={'constant_error': 0.3})
    gp1 = GP(line_data(), matern_1d(), **args)
    gp1.train()
    gp2 = GP(line_data(), matern_1d(), **args)   # same configuration: same instance, model loaded from disk
    assert gp2.instance == gp1.instance
    gp2.train()
    x = np.array([[2.5], [7.5]])
    np.testing.assert_allclose(gp2.predict(x)[0], gp1.predict(x)[0])


def test_kernels_on_separate_inputs_are_multiplied():
    k = Kernel({('matern', 'x'): [0], ('rbf', 't'): [1]}, kernel_concatination='*')
    k.add_kernel_param('matern', 'x', 'length_scale', 1.0).add_kernel_param('matern', 'x', 'nu', 1.5)
    k.add_kernel_param('rbf', 't', 'length_scale', 2.0)
    built = k.get_kernel()
    assert isinstance(built, Product)
    parts = {type(built.k1.base_kernel).__name__: built.k1.dims, type(built.k2.base_kernel).__name__: built.k2.dims}
    assert parts == {'Matern': [0], 'RBF': [1]}   # each kernel sees only its own input column
    X = np.array([[0.0, 0.0], [1.0, 3.0]])
    m = Matern(length_scale=1.0, nu=1.5)(X[:, [0]])
    r = RBF(length_scale=2.0)(X[:, [1]])
    np.testing.assert_allclose(built(X), m * r)


@pytest.mark.parametrize('kind, y', [('identity', 3.0), ('log', 3.0), ('log1p', 3.0), ('sqrt', 3.0)])
def test_transformations_invert(kind, y):
    t = Transformation(kind)
    np.testing.assert_allclose(t.inverse_transform(t.transform(np.array([y]))), [y])
